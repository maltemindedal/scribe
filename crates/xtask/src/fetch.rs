//! Download-and-verify logic for `cargo xtask models fetch`.

use std::fs::{self, File, TryLockError};
use std::io::{IsTerminal, Read, Write};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use crate::manifest::Model;
use crate::sha256;

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The file was already there and valid; nothing was downloaded.
    Present,
    Downloaded,
}

/// Fetches `url` into `dest`. Abstracted so tests need no network.
pub type Downloader<'a> = &'a dyn Fn(&str, &Path) -> Result<(), String>;

/// The bounds on one download. `transfer` enforces them itself, so they hold
/// whatever curl does.
struct Limits {
    attempts: u32,
    /// The pause before the second attempt. It doubles for each later one.
    backoff: Duration,
    /// The longest wait for more data. `curl_args` has a lower limit, so
    /// curl normally stops first and says why.
    stall: Duration,
    /// Covers all attempts and pauses together.
    total: Duration,
}

impl Limits {
    /// The time grows with the pinned size. 1 Mbit/s (125,000 bytes per
    /// second) is slow but finishes, and the largest pin gets 3.5 hours. The
    /// ten minutes on top let every attempt of a small file stall in full.
    fn for_size(size: u64) -> Self {
        Limits {
            attempts: 4,
            backoff: Duration::from_secs(1),
            stall: Duration::from_secs(120),
            total: Duration::from_secs(600 + size / 125_000),
        }
    }
}

/// How long to wait for another fetch. One lock covers a directory, and its
/// owner takes it again for each model, so a waiter can sit through all of
/// them. This is longer than `Limits::total` of all pins together.
const LOCK_WAIT: Duration = Duration::from_secs(8 * 60 * 60);

/// The pause between two looks at a lock or at a curl that is about to exit.
const POLL: Duration = Duration::from_millis(20);

/// Downloads at most `size` bytes with `curl`, which follows redirects and
/// fails on HTTP errors.
///
/// Every failure is retried, not only the ones curl deems transient, except
/// a response over the pinned size and a curl stopped by a signal.
/// A progress bar is shown when stderr is a terminal, and nothing but errors
/// otherwise, so CI logs stay short. Needs curl 8.4.0 or later, which
/// `verify.sh doctor` checks.
pub fn curl(url: &str, dest: &Path, size: u64) -> Result<(), String> {
    let command = |remaining| {
        let mut curl = Command::new("curl");
        curl.args(curl_args(url, size, remaining));
        curl
    };
    transfer(&command, dest, size, &Limits::for_size(size)).map_err(|e| format!("{e} for {url}"))
}

/// The limits are repeated here so that curl reports what it hit, and so that
/// it also ends when this process was killed. Before curl 8.4.0,
/// `--max-filesize` did nothing for a response that declares no length.
fn curl_args(url: &str, size: u64, remaining: Duration) -> Vec<String> {
    let progress = if std::io::stderr().is_terminal() {
        "--progress-bar"
    } else {
        "--silent"
    };
    // Round up, because 0 means no limit.
    let max_time = (remaining.as_secs() + 1).to_string();
    let size = size.to_string();
    [
        "--disable",
        "--fail",
        progress,
        "--show-error",
        "--location",
        "--max-redirs",
        "5",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "30",
        // Stop below 1 KiB/s for a minute.
        "--speed-limit",
        "1024",
        "--speed-time",
        "60",
        "--max-time",
        &max_time,
        "--max-filesize",
        &size,
        url,
    ]
    .map(String::from)
    .to_vec()
}

struct Failure {
    message: String,
    retry: bool,
}

impl Failure {
    fn retry(message: String) -> Self {
        Failure {
            message,
            retry: true,
        }
    }

    fn last(message: String) -> Self {
        Failure {
            message,
            retry: false,
        }
    }
}

/// Runs `command`, which gets the time that is left, until its output is in
/// `dest` or a limit is reached.
fn transfer(
    command: &dyn Fn(Duration) -> Command,
    dest: &Path,
    size: u64,
    limits: &Limits,
) -> Result<(), String> {
    let deadline = Instant::now() + limits.total;
    let mut backoff = limits.backoff;
    let mut attempt = 1;
    loop {
        let command = command(deadline.saturating_duration_since(Instant::now()));
        let failure = match attempt_transfer(command, dest, size, limits.stall, deadline) {
            Ok(()) => return Ok(()),
            Err(failure) => failure,
        };
        if !failure.retry {
            return Err(failure.message);
        }
        if attempt == limits.attempts {
            return Err(format!("{} after {attempt} attempts", failure.message));
        }
        if Instant::now() + backoff >= deadline {
            return Err(format!(
                "{}, and the time limit of {:?} leaves no time for another attempt",
                failure.message, limits.total
            ));
        }
        std::thread::sleep(backoff);
        backoff *= 2;
        attempt += 1;
    }
}

fn attempt_transfer(
    mut command: Command,
    dest: &Path,
    size: u64,
    stall: Duration,
    deadline: Instant,
) -> Result<(), Failure> {
    // Only this process writes the file. When it is killed, a surviving curl
    // writes to a closed pipe and cannot touch the file of a later fetch.
    let output = File::options()
        .write(true)
        .truncate(true)
        .open(dest)
        .map_err(|e| Failure::last(format!("cannot open {}: {e}", dest.display())))?;
    let mut child = command
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| Failure::last(format!("cannot run `curl` (is it installed?): {e}")))?;
    let result = receive(&mut child, output, size, stall, deadline);
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

/// Copies the output of `child` and waits for it to exit.
fn receive(
    child: &mut Child,
    mut output: File,
    size: u64,
    stall: Duration,
    deadline: Instant,
) -> Result<(), Failure> {
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| Failure::last("curl has no output pipe".into()))?;
    let (sender, chunks) = sync_channel(1);
    // A read has no timeout, so it gets its own thread. Nothing joins it: a
    // process that curl started can hold the pipe open after curl is gone.
    let read_all = move || {
        loop {
            #[expect(clippy::disallowed_methods, reason = "constant size")]
            let mut chunk = vec![0; 64 * 1024];
            let read = stdout.read(&mut chunk).map(|n| {
                chunk.truncate(n);
                chunk
            });
            let end = !matches!(&read, Ok(chunk) if !chunk.is_empty());
            if sender.send(read).is_err() || end {
                return;
            }
        }
    };
    std::thread::Builder::new()
        .spawn(read_all)
        .map_err(|e| Failure::last(format!("cannot start a thread: {e}")))?;
    let remaining = || deadline.saturating_duration_since(Instant::now());
    let expired = |what: &str| {
        Failure::retry(if remaining().is_zero() {
            "the transfer reached its time limit".into()
        } else {
            format!("{what} for {stall:?}")
        })
    };
    let too_large = || {
        Failure::last(format!(
            "the response is larger than the pinned {size} bytes"
        ))
    };
    let mut written = 0;
    loop {
        let chunk = chunks
            .recv_timeout(stall.min(remaining()))
            .map_err(|_| expired("curl sent no data"))?
            .map_err(|e| Failure::retry(format!("cannot read from curl: {e}")))?;
        if chunk.is_empty() {
            break;
        }
        written += chunk.len() as u64;
        if written > size {
            return Err(too_large());
        }
        output
            .write_all(&chunk)
            .map_err(|e| Failure::last(format!("cannot write the download: {e}")))?;
    }
    let exit_by = deadline.min(Instant::now() + stall);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < exit_by => std::thread::sleep(POLL),
            Ok(None) => return Err(expired("curl closed its output but did not exit")),
            Err(e) => return Err(Failure::last(format!("cannot wait for curl: {e}"))),
        }
    };
    let message = format!("curl failed with {status}");
    match status.code() {
        Some(0) => Ok(()),
        // curl stopped at --max-filesize.
        Some(63) => Err(too_large()),
        // A signal, such as Ctrl-C, is a cancellation.
        None => Err(Failure::last(message)),
        Some(_) => Err(Failure::retry(message)),
    }
}

/// Checks the size, then the SHA-256, of `path` against the manifest entry.
pub fn verify(path: &Path, model: &Model) -> Result<(), String> {
    let size = fs::metadata(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?
        .len();
    if size != model.size {
        return Err(format!(
            "size mismatch for {}: expected {} bytes, found {size}",
            path.display(),
            model.size
        ));
    }
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let actual =
        sha256::hex_digest(file).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if actual != model.sha256 {
        return Err(format!(
            "checksum mismatch for {}: expected sha256 {}, found {actual}",
            path.display(),
            model.sha256
        ));
    }
    Ok(())
}

/// Both sets use the same namespace so fetching all can reuse the CI set.
pub fn cache_dir(root: &Path, manifest: &str) -> Result<PathBuf, String> {
    let digest = sha256::hex_digest(manifest.as_bytes()).map_err(|e| e.to_string())?;
    let dir = root.join(digest);
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let meta = dir.symlink_metadata().map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(format!(
            "expected a private cache directory at {}",
            dir.display()
        ));
    }
    dir.canonicalize()
        .map_err(|e| format!("cannot resolve {}: {e}", dir.display()))
}

fn check_existing(path: &Path, model: &Model, shared: bool) -> Result<Outcome, String> {
    if shared {
        let meta = path
            .symlink_metadata()
            .map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
        if !meta.is_file() || !meta.permissions().readonly() {
            return Err(format!(
                "expected a read-only regular file at {}",
                path.display()
            ));
        }
    }
    verify(path, model).map_err(|e| {
        format!("{e}\nThe file is corrupt or from another revision; delete it and re-run.")
    })?;
    Ok(Outcome::Present)
}

/// Keep existing local files. Only link verified cache entries into the
/// worktree, leaving writable outputs like reference/ local.
pub fn ensure(
    dir: &Path,
    model: &Model,
    download: Downloader,
    cache: Option<&Path>,
) -> Result<Outcome, String> {
    let Some(cache) = cache else {
        return ensure_file(dir, model, download, false);
    };
    let local = dir.join(&model.dest);
    let cached = cache.join(&model.dest);
    if fs::read_link(&local).is_ok_and(|path| path == cached) {
        return ensure_file(cache, model, download, true);
    }
    if local.exists() || local.is_symlink() {
        return check_existing(&local, model, false);
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let outcome = ensure_file(cache, model, download, true)?;
    // Never hold both locks. A normal fetch could have finished locally.
    let published = || local.exists() || local.is_symlink();
    let Some(_lock) = lock_dir(dir, LOCK_WAIT, &published)? else {
        return check_existing(&local, model, false);
    };
    symlink(&cached, &local).map_err(|e| {
        format!(
            "cannot link {} to {}: {e}",
            local.display(),
            cached.display()
        )
    })?;
    Ok(outcome)
}

/// Waits up to `wait` for the lock on `dir`. Returns `None` without the lock
/// once `published` says that the wanted file is there, because the owner may
/// go on to other models and leave no gap that a waiter would catch.
///
/// The system releases a directory lock when its owner exits, however it
/// exits, so a dead owner needs no cleanup. A waiter never breaks the lock:
/// the owner is alive, and its own limits end it.
fn lock_dir(
    dir: &Path,
    wait: Duration,
    published: &dyn Fn() -> bool,
) -> Result<Option<File>, String> {
    let lock = File::open(dir).map_err(|e| format!("cannot open {}: {e}", dir.display()))?;
    let give_up = Instant::now() + wait;
    let mut announced = false;
    loop {
        let locked = match lock.try_lock() {
            Ok(()) => true,
            Err(TryLockError::WouldBlock) => false,
            Err(TryLockError::Error(e)) => {
                return Err(format!("cannot lock {}: {e}", dir.display()));
            }
        };
        // Look only now: the last owner may have published just before.
        if published() {
            return Ok(None);
        }
        if locked {
            return Ok(Some(lock));
        }
        if Instant::now() >= give_up {
            return Err(format!(
                "another fetch kept {} locked while this one waited {wait:?}\n\
                 Let that fetch finish, or stop its process, then run the command again. \
                 The lock ends with the process, so there is no lock file to delete.",
                dir.display()
            ));
        }
        if !announced {
            eprintln!("waiting for another fetch to release {}", dir.display());
            announced = true;
        }
        std::thread::sleep(POLL);
    }
}

/// Serialize misses, including the second existence check and publication.
fn ensure_file(
    dir: &Path,
    model: &Model,
    download: Downloader,
    shared: bool,
) -> Result<Outcome, String> {
    let target = dir.join(&model.dest);
    let published = || target.exists() || target.is_symlink();
    if published() {
        return check_existing(&target, model, shared);
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let Some(_lock) = lock_dir(dir, LOCK_WAIT, &published)? else {
        return check_existing(&target, model, shared);
    };
    // A killed process cannot clean up its partial download. The directory
    // lock excludes other fetchers. Unlink only this model's reserved scratch
    // file so a surviving writer cannot change the inode we publish.
    let part = dir.join(format!(".{}.part", model.dest));
    match fs::remove_file(&part) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot remove {}: {e}", part.display())),
    }
    File::create_new(&part).map_err(|e| format!("cannot create {}: {e}", part.display()))?;
    let result = download(&model.url(), &part).and_then(|()| {
        verify(&part, model)
            .map_err(|e| format!("download of {} failed verification: {e}", model.name))?;
        if shared {
            fs::set_permissions(&part, fs::Permissions::from_mode(0o400))
                .map_err(|e| format!("cannot protect {}: {e}", part.display()))?;
        }
        fs::rename(&part, &target)
            .map_err(|e| format!("cannot move {} into place: {e}", part.display()))?;
        Ok(Outcome::Downloaded)
    });
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Set;
    use std::cell::Cell;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("xtask-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn model() -> Model {
        Model {
            name: "abc".into(),
            repo: "o/r".into(),
            file: "abc.bin".into(),
            dest: "abc.bin".into(),
            revision: "0".repeat(40),
            // sha256("abc")
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
            size: 3,
            license: "MIT".into(),
            role: "test".into(),
            set: Set::Ci,
        }
    }

    fn good(_: &str, path: &Path) -> Result<(), String> {
        fs::write(path, b"abc").map_err(|e| e.to_string())
    }

    /// Limits that no test reaches, so a slow machine cannot trip them. A test
    /// shortens only the limit whose expiry it expects.
    const PATIENT: Limits = Limits {
        attempts: 3,
        backoff: Duration::from_millis(1),
        stall: Duration::from_secs(120),
        total: Duration::from_secs(600),
    };

    /// Runs `script` in place of curl. Each run adds a line to `<dir>/calls`.
    fn transfer_with(
        dir: &Path,
        script: &str,
        size: u64,
        limits: &Limits,
    ) -> (Result<(), String>, usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("part"), b"").unwrap();
        fs::write(dir.join("calls"), b"").unwrap();
        let command = |_| {
            let mut sh = Command::new("/bin/sh");
            sh.arg("-c")
                .arg(format!("echo >> calls; {script}"))
                .current_dir(dir);
            sh
        };
        let result = transfer(&command, &dir.join("part"), size, limits);
        let calls = fs::read(dir.join("calls")).unwrap().len();
        (result, calls)
    }

    #[test]
    fn an_endless_response_is_cut_at_the_pinned_size_and_not_retried() {
        let dir = scratch("oversized");
        let (result, calls) = transfer_with(&dir, "while :; do echo aaaaaaa; done", 20, &PATIENT);
        let err = result.unwrap_err();
        assert!(err.contains("larger than the pinned 20 bytes"), "{err}");
        assert!(fs::metadata(dir.join("part")).unwrap().len() <= 20);
        assert_eq!(calls, 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_response_of_exactly_the_pinned_size_is_kept() {
        let dir = scratch("exact");
        let (result, calls) = transfer_with(&dir, "printf abc", 3, &PATIENT);
        assert_eq!((result, calls), (Ok(()), 1));
        assert_eq!(fs::read(dir.join("part")).unwrap(), b"abc");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_stalled_transfer_is_stopped_after_the_last_attempt() {
        let dir = scratch("stalled");
        let limits = Limits {
            stall: Duration::from_millis(50),
            ..PATIENT
        };
        let started = Instant::now();
        let (result, _) = transfer_with(&dir, "printf a; exec sleep 300", 3, &limits);
        let err = result.unwrap_err();
        assert!(err.contains("no data for"), "{err}");
        assert!(err.contains("after 3 attempts"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(300));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_stall_ends_even_when_a_child_of_curl_keeps_the_pipe_open() {
        let dir = scratch("grandchild");
        let limits = Limits {
            attempts: 1,
            stall: Duration::from_millis(50),
            ..PATIENT
        };
        let started = Instant::now();
        let (result, _) = transfer_with(&dir, "sleep 20 2> /dev/null; :", 3, &limits);
        assert!(result.unwrap_err().contains("no data for"));
        assert!(started.elapsed() < Duration::from_secs(20));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_curl_that_closes_its_output_but_never_exits_is_stopped() {
        let dir = scratch("no-exit");
        let limits = Limits {
            attempts: 1,
            stall: Duration::from_millis(50),
            ..PATIENT
        };
        let (result, _) = transfer_with(&dir, "exec >&-; exec sleep 300", 3, &limits);
        // On a busy machine the limit can pass before the shell closes its
        // output. Without a limit on the exit, this test would hang.
        assert!(result.unwrap_err().contains("for 50ms"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_trickle_cannot_outlast_the_total_time_or_start_another_attempt() {
        let dir = scratch("trickle");
        let limits = Limits {
            total: Duration::from_millis(300),
            ..PATIENT
        };
        let script = "while :; do printf a; sleep 0.01; done";
        let (result, calls) = transfer_with(&dir, script, u64::MAX, &limits);
        let err = result.unwrap_err();
        assert!(err.contains("no time for another attempt"), "{err}");
        assert!(calls <= 1, "{calls} attempts");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retry_starts_from_an_empty_file() {
        let dir = scratch("second-attempt");
        let script = "if [ -e seen ]; then printf ab; else : > seen; printf xyz; exit 56; fi";
        let (result, calls) = transfer_with(&dir, script, 3, &PATIENT);
        assert_eq!((result, calls), (Ok(()), 2));
        assert_eq!(fs::read(dir.join("part")).unwrap(), b"ab");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn retries_end_and_a_rejected_size_or_a_signal_is_not_retried() {
        let dir = scratch("attempts");
        let (result, calls) = transfer_with(&dir, "exit 22", 3, &PATIENT);
        let err = result.unwrap_err();
        assert!(err.contains("after 3 attempts"), "{err}");
        assert_eq!(calls, 3);
        // 63 is curl's --max-filesize error. A signal is a cancellation.
        for script in ["exit 63", "kill -TERM $$"] {
            let (result, calls) = transfer_with(&dir, script, 3, &PATIENT);
            let err = result.unwrap_err();
            assert_eq!(
                err.contains("larger than the pinned 3 bytes"),
                script == "exit 63"
            );
            assert_eq!(calls, 1, "{script}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn curl_gets_the_same_bounds_and_stays_on_https() {
        let args = curl_args("https://h/f", 3, Duration::from_millis(1500));
        let value = |flag: &str| {
            let at = args.iter().position(|a| a == flag).unwrap();
            args[at + 1].as_str()
        };
        // curl reads its configuration file unless this comes first.
        assert_eq!(args[0], "--disable");
        assert_eq!(value("--proto"), "=https");
        assert_eq!(value("--proto-redir"), "=https");
        assert_eq!(value("--max-redirs"), "5");
        assert_eq!(value("--max-filesize"), "3");
        assert_eq!(value("--max-time"), "2");
        assert_eq!(value("--connect-timeout"), "30");
        assert_eq!(value("--speed-limit"), "1024");
        assert_eq!(value("--speed-time"), "60");
        assert_eq!(args.last().unwrap(), "https://h/f");
        // 0 would mean no limit.
        let args = curl_args("https://h/f", 3, Duration::ZERO);
        let at = args.iter().position(|a| a == "--max-time").unwrap();
        assert_eq!(args[at + 1], "1");
    }

    #[test]
    fn every_pin_fits_a_slow_connection_and_the_wait_of_a_second_fetch() {
        use crate::manifest::{MANIFEST, parse};
        let mut all = Duration::ZERO;
        for model in parse(MANIFEST).unwrap() {
            let limits = Limits::for_size(model.size);
            // 1 Mbit/s, or 125,000 bytes per second.
            let slow = Duration::from_secs(model.size / 125_000);
            assert!(limits.total > slow, "{}", model.name);
            all += limits.total;
        }
        // The owner may fetch every other model before the waiter's.
        assert!(all < LOCK_WAIT, "{all:?}");
        // A small file still gets every attempt when each one stalls.
        let limits = Limits::for_size(1);
        assert!(limits.total > limits.stall * limits.attempts);
    }

    #[test]
    fn a_waiter_gives_up_without_taking_the_lock_and_can_try_again() {
        let dir = scratch("waiter");
        fs::create_dir_all(&dir).unwrap();
        let owner = lock_dir(&dir, Duration::ZERO, &|| false).unwrap().unwrap();
        let err = lock_dir(&dir, Duration::from_millis(30), &|| false).unwrap_err();
        assert!(err.contains(&dir.display().to_string()), "{err}");
        assert!(err.contains("run the command again"), "{err}");
        assert!(matches!(
            File::open(&dir).unwrap().try_lock(),
            Err(TryLockError::WouldBlock)
        ));
        drop(owner);
        // Wait, because a process that another test starts right now holds a
        // copy of the lock until it runs its program.
        assert!(lock_dir(&dir, PATIENT.stall, &|| false).unwrap().is_some());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_waiter_stops_waiting_when_its_file_is_published() {
        let dir = scratch("published");
        fs::create_dir_all(&dir).unwrap();
        // The owner goes on to its next model and never releases the lock.
        let _owner = lock_dir(&dir, Duration::ZERO, &|| false).unwrap().unwrap();
        let looks = Cell::new(0);
        let published = || {
            looks.set(looks.get() + 1);
            looks.get() == 3
        };
        assert!(lock_dir(&dir, PATIENT.stall, &published).unwrap().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn retry_reclaims_only_the_interrupted_model_download() {
        let dir = scratch("retry");
        fs::create_dir_all(&dir).unwrap();
        let stale = dir.join(".abc.bin.part");
        let mut interrupted = File::create(&stale).unwrap();
        interrupted.write_all(b"partial").unwrap();
        let other = dir.join(".other.bin.part");
        fs::write(&other, b"untouched").unwrap();
        assert_eq!(ensure(&dir, &model(), &good, None), Ok(Outcome::Downloaded));
        interrupted.write_all(b"late").unwrap();
        assert_eq!(fs::read(dir.join("abc.bin")).unwrap(), b"abc");
        assert!(!stale.exists());
        assert_eq!(fs::read(other).unwrap(), b"untouched");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cache_is_private_and_keyed_by_the_entire_manifest() {
        let root = scratch("key");
        let cache = cache_dir(&root, "abc").unwrap();
        assert_eq!(cache, root.canonicalize().unwrap().join(model().sha256));
        assert_eq!(cache, cache_dir(&root, "abc").unwrap());
        assert_ne!(cache, cache_dir(&root, "abd").unwrap());
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(cache_dir(&root, "abc").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn simultaneous_worktrees_download_once_and_only_share_read_only_files() {
        use std::sync::Barrier;
        let root = scratch("concurrent");
        let cache = cache_dir(&root, "pins").unwrap();
        let dirs = [root.join("first"), root.join("second")];
        let start = Barrier::new(2);
        let fetch = |dir: &Path| {
            start.wait();
            ensure(
                dir,
                &model(),
                &|url, path| {
                    // Publication must wait for verification, even with a second fetch.
                    assert!(matches!(
                        File::open(&cache).unwrap().try_lock(),
                        Err(TryLockError::WouldBlock)
                    ));
                    fs::write(path, b"a").unwrap();
                    assert!(!cache.join("abc.bin").exists());
                    assert!(dirs.iter().all(|d| !d.join("abc.bin").is_symlink()));
                    good(url, path)
                },
                Some(&cache),
            )
            .unwrap()
        };
        let outcomes = std::thread::scope(|scope| {
            let other = scope.spawn(|| fetch(&dirs[1]));
            [fetch(&dirs[0]), other.join().unwrap()]
        });
        assert!(outcomes.contains(&Outcome::Downloaded));
        assert!(outcomes.contains(&Outcome::Present));
        for dir in &dirs {
            let local = dir.join("abc.bin");
            assert_eq!(fs::read_link(&local).unwrap(), cache.join("abc.bin"));
            assert!(local.metadata().unwrap().permissions().readonly());
            assert_eq!(fs::read(local).unwrap(), b"abc");
            fs::create_dir(dir.join("reference")).unwrap();
        }
        assert!(!cache.join("reference").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corrupt_cache_hit_fails_without_linking_or_overwriting() {
        let root = scratch("cache-corrupt");
        let cache = cache_dir(&root, "pins").unwrap();
        let dir = root.join("worktree");
        let target = cache.join("abc.bin");
        fs::write(&target, b"abd").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o400)).unwrap();
        let err = ensure(&dir, &model(), &good, Some(&cache)).unwrap_err();
        assert!(err.contains("checksum mismatch"), "{err}");
        assert_eq!(fs::read(target).unwrap(), b"abd");
        assert!(!dir.join("abc.bin").is_symlink());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cache_rejects_writable_files_and_symlinks_even_with_correct_bytes() {
        let root = scratch("cache-unsafe");
        let cache = cache_dir(&root, "pins").unwrap();
        let dir = root.join("worktree");
        let target = cache.join("abc.bin");
        fs::write(&target, b"abc").unwrap();
        assert!(ensure(&dir, &model(), &good, Some(&cache)).is_err());
        let other = root.join("other");
        fs::rename(&target, &other).unwrap();
        fs::set_permissions(&other, fs::Permissions::from_mode(0o400)).unwrap();
        symlink(other, &target).unwrap();
        assert!(ensure(&dir, &model(), &good, Some(&cache)).is_err());
        assert!(!dir.join("abc.bin").is_symlink());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_cache_fill_leaves_no_link_or_partial_and_can_retry() {
        let root = scratch("cache-retry");
        let cache = cache_dir(&root, "pins").unwrap();
        let dir = root.join("worktree");
        let bad = |_: &str, p: &Path| fs::write(p, b"abd").map_err(|e| e.to_string());
        assert!(ensure(&dir, &model(), &bad, Some(&cache)).is_err());
        assert_eq!(fs::read_dir(&cache).unwrap().count(), 0);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        assert_eq!(
            ensure(&dir, &model(), &good, Some(&cache)),
            Ok(Outcome::Downloaded)
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn downloads_then_is_a_no_op() {
        let dir = scratch("noop");
        let calls = Cell::new(0);
        let good = |_: &str, p: &Path| {
            calls.set(calls.get() + 1);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"abc").map_err(|e| e.to_string())
        };
        assert_eq!(ensure(&dir, &model(), &good, None), Ok(Outcome::Downloaded));
        assert_eq!(ensure(&dir, &model(), &good, None), Ok(Outcome::Present));
        assert_eq!(calls.get(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupted_download_fails_and_leaves_nothing() {
        let dir = scratch("bad-download");
        // Right size, wrong content: only the checksum can catch it.
        let bad = |_: &str, p: &Path| fs::write(p, b"abd").map_err(|e| e.to_string());
        let err = ensure(&dir, &model(), &bad, None).unwrap_err();
        assert!(err.contains("checksum mismatch"), "{err}");
        assert!(!dir.join("abc.bin").exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn failed_download_propagates_and_leaves_nothing() {
        let dir = scratch("failed-download");
        // A transfer that dies halfway: some bytes written, then an error.
        let failing = |_: &str, p: &Path| -> Result<(), String> {
            fs::write(p, b"a").unwrap();
            Err("connection reset".into())
        };
        assert_eq!(
            ensure(&dir, &model(), &failing, None),
            Err("connection reset".into())
        );
        assert!(!dir.join("abc.bin").exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupted_existing_file_fails_with_a_clear_message() {
        let dir = scratch("bad-existing");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("abc.bin"), b"abd").unwrap();
        let never = |_: &str, _: &Path| -> Result<(), String> { panic!("must not download") };
        let err = ensure(&dir, &model(), &never, None).unwrap_err();
        assert!(err.contains("checksum mismatch"), "{err}");
        assert!(err.contains("delete it"), "{err}");
        assert_eq!(fs::read(dir.join("abc.bin")).unwrap(), b"abd");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn truncated_file_reports_size() {
        let dir = scratch("truncated");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("abc.bin"), b"ab").unwrap();
        let never = |_: &str, _: &Path| -> Result<(), String> { panic!("must not download") };
        let err = ensure(&dir, &model(), &never, None).unwrap_err();
        assert!(err.contains("size mismatch"), "{err}");
        fs::remove_dir_all(&dir).unwrap();
    }
}
