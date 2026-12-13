//! Download-and-verify logic for `cargo xtask models fetch`.

use std::fs::{self, File};
use std::io::IsTerminal;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Downloads with `curl`, which follows redirects and fails on HTTP errors.
///
/// Every failure is retried, not only the ones curl deems transient; a retry
/// truncates the output file first, and `ensure` verifies the result anyway.
/// A progress bar is shown when stderr is a terminal, and nothing but errors
/// otherwise, so CI logs stay short. Needs curl 7.71 or later.
pub fn curl(url: &str, dest: &Path) -> Result<(), String> {
    let progress = if std::io::stderr().is_terminal() {
        "--progress-bar"
    } else {
        "--silent"
    };
    // Open the file in the lock holder. A surviving curl can then write
    // only to its old inode after a replacement fetch unlinks it. Curl's
    // retry logic cannot rewind redirected stdout, so reopen for each try.
    let mut attempt = 0;
    loop {
        let output = File::options()
            .write(true)
            .truncate(true)
            .open(dest)
            .map_err(|e| format!("cannot open {}: {e}", dest.display()))?;
        let status = Command::new("curl")
            .args([
                "--disable",
                "--fail",
                progress,
                "--show-error",
                "--location",
                "--connect-timeout",
                "30",
            ])
            .arg(url)
            .stdout(output)
            .status()
            .map_err(|e| format!("cannot run `curl` (is it installed?): {e}"))?;
        if status.success() {
            return Ok(());
        }
        if attempt == 3 || status.code().is_none() {
            return Err(format!("curl failed with {status} for {url}"));
        }
        std::thread::sleep(std::time::Duration::from_secs(1 << attempt));
        attempt += 1;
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
    let _lock = lock_dir(dir)?;
    if local.exists() || local.is_symlink() {
        return check_existing(&local, model, false);
    }
    symlink(&cached, &local).map_err(|e| {
        format!(
            "cannot link {} to {}: {e}",
            local.display(),
            cached.display()
        )
    })?;
    Ok(outcome)
}

/// Unix directory locks are released on exit and need no lock file cleanup.
fn lock_dir(dir: &Path) -> Result<File, String> {
    let lock = File::open(dir).map_err(|e| format!("cannot open {}: {e}", dir.display()))?;
    lock.lock()
        .map_err(|e| format!("cannot lock {}: {e}", dir.display()))?;
    Ok(lock)
}

/// Serialize misses, including the second existence check and publication.
fn ensure_file(
    dir: &Path,
    model: &Model,
    download: Downloader,
    shared: bool,
) -> Result<Outcome, String> {
    let target = dir.join(&model.dest);
    if target.exists() || target.is_symlink() {
        return check_existing(&target, model, shared);
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let _lock = lock_dir(dir)?;
    if target.exists() || target.is_symlink() {
        return check_existing(&target, model, shared);
    }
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

    #[test]
    fn retry_reclaims_only_the_interrupted_model_download() {
        let dir = scratch("retry");
        fs::create_dir_all(&dir).unwrap();
        let stale = dir.join(".abc.bin.part");
        let mut interrupted = File::create(&stale).unwrap();
        use std::io::Write;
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
                        Err(std::fs::TryLockError::WouldBlock)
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
