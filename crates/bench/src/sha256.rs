//! SHA-256, for checking the files of a dump.
//!
//! The algorithm is the source file that `xtask` uses, compiled into this
//! crate. That is one copy of the code and no dependency on a developer tool.
//! The file stays in `xtask` because `verify.sh` builds `crates/xtask/src` on
//! its own, outside the workspace.

#[path = "../../xtask/src/sha256.rs"]
mod xtask;

pub use xtask::hex_digest;

/// The lowercase hex SHA-256 of `bytes`.
pub fn of(bytes: &[u8]) -> String {
    // Reading a slice cannot fail.
    hex_digest(bytes).unwrap_or_default()
}

/// Whether `s` is written the way [`hex_digest`] writes a digest.
pub fn is_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
