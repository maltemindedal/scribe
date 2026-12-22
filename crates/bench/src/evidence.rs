//! Where a dump came from.
//!
//! Three files next to `index.tsv` say what was run and fix the result:
//!
//! - `BUILD_INFO`: `key=value` lines. The one line in another form is
//!   llama.cpp's `system_info: ...`, read as the key `system_info`.
//! - `tokens.txt`: the token ids, separated by whitespace.
//! - `SHA256SUMS`: the output of `sha256sum` for every other file of the dump.
//!
//! `tools/llama.cpp/run.sh` writes them for llama.cpp, [`write`] for Scribe.
//! [`read`] refuses a directory in which a file is missing, has another
//! checksum, or is used without having one.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::Path;

use crate::dump::Dump;
use crate::sha256;

const BUILD_INFO: &str = "BUILD_INFO";
const TOKENS: &str = "tokens.txt";
const SUMS: &str = "SHA256SUMS";

/// What `scribe` ran to make a dump.
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    pub ids: &'a [u32],
    pub model_sha256: &'a str,
    /// `general.architecture` of the model.
    pub architecture: &'a str,
    /// The numerical mode: the precision and the kernels.
    pub mode: &'a str,
    pub threads: usize,
}

/// The checked evidence of one dump.
#[derive(Debug)]
pub struct Evidence {
    pub info: BTreeMap<String, String>,
    pub ids: Vec<u32>,
    /// The SHA-256 of `SHA256SUMS`. Two dumps with the same one are the same.
    pub sums_sha256: String,
    pub dump: Dump,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceError(String);

impl fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvidenceError {}

/// The instruction set extensions the build may use. The compiler can use them
/// for scalar code too.
fn isa() -> String {
    macro_rules! enabled {
        ($($feature:tt)*) => {
            [$(($feature, cfg!(target_feature = $feature))),*]
        };
    }
    let mut isa = std::env::consts::ARCH.to_owned();
    for (name, on) in enabled!(
        "neon" "dotprod" "fp16" "i8mm" "sse2" "avx" "avx2" "fma" "f16c" "avxvnni" "avx512f"
        "avx512vnni"
    ) {
        if on {
            isa.push('+');
            isa.push_str(name);
        }
    }
    isa
}

/// Adds the evidence of `run` to the dump that [`crate::dump::write`] wrote in
/// `dir`.
pub fn write(dir: impl AsRef<Path>, run: &Run) -> io::Result<()> {
    let dir = dir.as_ref();
    let ids: Vec<String> = run.ids.iter().map(u32::to_string).collect();
    fs::write(dir.join(TOKENS), ids.join(" ") + "\n")?;
    let info = [
        ("engine", "scribe"),
        ("scribe_version", env!("CARGO_PKG_VERSION")),
        ("compiler", env!("BENCH_COMPILER")),
        ("target", env!("BENCH_TARGET")),
        ("isa", &isa()),
        ("threads", &run.threads.to_string()),
        ("architecture", run.architecture),
        ("mode", run.mode),
        ("model_sha256", run.model_sha256),
    ];
    let info: String = info.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
    fs::write(dir.join(BUILD_INFO), info)?;
    write_sums(dir)
}

/// Writes `SHA256SUMS` for the files of the dump in `dir`.
pub fn write_sums(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    let dump = Dump::open(dir).map_err(io::Error::other)?;
    let mut sums = String::new();
    for name in files(&dump) {
        let digest = sha256::hex_digest(File::open(dir.join(name))?)?;
        sums.push_str(&format!("{digest}  {name}\n"));
    }
    fs::write(dir.join(SUMS), sums)
}

/// Every file that a comparison reads, apart from `SHA256SUMS`.
fn files(dump: &Dump) -> impl Iterator<Item = &str> {
    ["index.tsv", TOKENS, BUILD_INFO]
        .into_iter()
        .chain(dump.entries.iter().map(|e| e.file.as_str()))
}

/// Reads the evidence in `dir` and checks every file against its checksum.
pub fn read(dir: impl AsRef<Path>) -> Result<Evidence, EvidenceError> {
    let dir = dir.as_ref();
    let text = |name: &str| {
        let path = dir.join(name);
        fs::read_to_string(&path).map_err(|e| EvidenceError(format!("{}: {e}", path.display())))
    };
    let sums_text = text(SUMS)?;
    let sums = parse_sums(&sums_text)?;
    for (name, digest) in &sums {
        let path = dir.join(name);
        let actual = File::open(&path)
            .and_then(sha256::hex_digest)
            .map_err(|e| EvidenceError(format!("{}: {e}", path.display())))?;
        if actual != *digest {
            return Err(EvidenceError(format!("{name} does not match {SUMS}")));
        }
    }
    let dump = Dump::open(dir).map_err(|e| EvidenceError(e.to_string()))?;
    if let Some(name) = files(&dump).find(|name| !sums.contains_key(name)) {
        return Err(EvidenceError(format!("{SUMS} does not list {name}")));
    }
    Ok(Evidence {
        info: parse_info(&text(BUILD_INFO)?)?,
        ids: parse_ids(&text(TOKENS)?)?,
        sums_sha256: sha256::of(sums_text.as_bytes()),
        dump,
    })
}

fn parse_sums(text: &str) -> Result<BTreeMap<&str, &str>, EvidenceError> {
    let mut sums = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let bad = |why| EvidenceError(format!("{SUMS} line {}: {why}", i + 1));
        let (digest, name) = line
            .split_once("  ")
            .filter(|(digest, name)| sha256::is_digest(digest) && !name.contains('/'))
            .ok_or_else(|| bad("expected a SHA-256, two spaces and a file name"))?;
        if sums.insert(name, digest).is_some() {
            return Err(bad("the file is already listed"));
        }
    }
    Ok(sums)
}

fn parse_info(text: &str) -> Result<BTreeMap<String, String>, EvidenceError> {
    let mut info = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let bad = |why| EvidenceError(format!("{BUILD_INFO} line {}: {why}", i + 1));
        let (key, value) = match line.strip_prefix("system_info: ") {
            Some(value) => ("system_info", value),
            None => line
                .split_once('=')
                .ok_or_else(|| bad("expected `key=value`"))?,
        };
        if info
            .insert(key.to_owned(), value.trim().to_owned())
            .is_some()
        {
            return Err(bad("the key is already set"));
        }
    }
    Ok(info)
}

fn parse_ids(text: &str) -> Result<Vec<u32>, EvidenceError> {
    text.split_whitespace()
        .map(|id| {
            id.parse()
                .map_err(|_| EvidenceError(format!("{TOKENS}: `{id}` is not a token id")))
        })
        .collect()
}
