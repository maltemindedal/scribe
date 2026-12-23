//! What reading a file may cost.

use crate::{Error, ErrorKind, Result};

/// The most that reading one file may cost. Going over one of them is
/// [`ErrorKind::LimitExceeded`], which names the field here to raise.
///
/// The defaults leave room above the largest value in the GGUF files of
/// `crates/xtask/models.toml`, which is given with each field. They bound a
/// parse on their own, so lower them only for a tighter budget.
///
/// The length of a whole file has its own limit,
/// [`LoadOptions::max_file_len`](crate::LoadOptions::max_file_len), because
/// only an owned load takes memory for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Bytes from the start of the file to the tensor data, and bytes of a
    /// witness. 64 MiB by default. The largest header has 5,951,136.
    pub max_header_len: u64,
    /// Metadata pairs. 4,096 by default. The most in one file is 37.
    pub max_kvs: u64,
    /// Tensors. 65,536 by default. The most in one file is 310.
    pub max_tensors: u64,
    /// Bytes of one key, name or string, also inside an array. 48 MiB by
    /// default. The longest is a chat template of 4,100 bytes, but GGUF also
    /// has a key for a whole `tokenizer.json`, which can take tens of
    /// megabytes. The default leaves 16 MiB of the header for the rest.
    pub max_string_len: u64,
    /// Bytes that the decoded header takes in memory, counted as 256 per
    /// pair and 576 per tensor. 64 MiB by default, which the default counts
    /// cannot reach. The largest header counts as 185,728. Arrays and strings
    /// stay in the header and are not counted.
    pub max_decoded_len: u64,
    /// Steps of the parser: one per pair, per tensor and per string in an
    /// array. 2,097,152 by default. The most for one file is 303,661. It also
    /// bounds a vocabulary built from such an array.
    pub max_work: u64,
    /// Bytes of a rendered [header card](crate::card). 8 MiB by default. The
    /// largest card has 54,730.
    pub max_card_len: u64,
    /// Bytes of a key or name that an error quotes. 256 by default. A longer
    /// one is not an error of its own: it is cut and ends in `...`.
    pub max_quoted_len: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_header_len: 64 << 20,
            max_kvs: 4096,
            max_tensors: 65_536,
            max_string_len: 48 << 20,
            max_decoded_len: 64 << 20,
            max_work: 1 << 21,
            max_card_len: 8 << 20,
            max_quoted_len: 256,
        }
    }
}

/// What a metadata pair counts for in [`Limits::max_decoded_len`]. Fixed, so
/// that a limit means the same for every compiler. A test compares it with
/// the types.
pub(crate) const KV_BYTES: u64 = 256;
/// What a tensor counts for in [`Limits::max_decoded_len`].
pub(crate) const TENSOR_BYTES: u64 = 576;

impl Limits {
    /// `name` as an error quotes it.
    pub(crate) fn quote(&self, name: &str) -> String {
        if name.len() <= self.max_quoted_len {
            return name.to_owned();
        }
        let cut = name.floor_char_boundary(self.max_quoted_len);
        format!("{}...", &name[..cut])
    }
}

/// What one parse has used so far.
pub(crate) struct Budget {
    pub limits: Limits,
    work: u64,
    decoded: u64,
}

/// Where a cost comes up: the field, and the offset for the error.
#[derive(Clone, Copy)]
pub(crate) struct At {
    pub field: &'static str,
    pub offset: u64,
}

impl At {
    pub fn check(self, needed: u64, limit: &'static str, max: u64) -> Result<()> {
        if needed <= max {
            return Ok(());
        }
        Err(Error {
            offset: self.offset,
            kind: ErrorKind::LimitExceeded {
                field: self.field,
                limit,
                needed,
                max,
            },
        })
    }

    pub fn out_of_memory(self) -> Error {
        Error {
            offset: self.offset,
            kind: ErrorKind::OutOfMemory { field: self.field },
        }
    }

    /// Makes room for `n` more items, or fails when there is no memory.
    pub fn reserve<T>(self, vec: &mut Vec<T>, n: usize) -> Result<()> {
        vec.try_reserve(n).map_err(|_| self.out_of_memory())
    }

    /// `vec.push(item)` that cannot end the process.
    pub fn push<T>(self, vec: &mut Vec<T>, item: T) -> Result<()> {
        self.reserve(vec, 1)?;
        vec.push(item);
        Ok(())
    }
}

impl Budget {
    pub fn new(limits: Limits) -> Self {
        Budget {
            limits,
            work: 0,
            decoded: 0,
        }
    }

    pub fn header(&self, end: u64, at: At) -> Result<()> {
        at.check(end, "max_header_len", self.limits.max_header_len)
    }

    pub fn string(&self, len: u64, at: At) -> Result<()> {
        at.check(len, "max_string_len", self.limits.max_string_len)
    }

    /// Accounts for `n` pairs before the first is read.
    pub fn kvs(&mut self, n: u64, at: At) -> Result<()> {
        at.check(n, "max_kvs", self.limits.max_kvs)?;
        self.decoded(n.saturating_mul(KV_BYTES), at)?;
        self.work(n, at)
    }

    /// Accounts for `n` tensors before the first is read.
    pub fn tensors(&mut self, n: u64, at: At) -> Result<()> {
        at.check(n, "max_tensors", self.limits.max_tensors)?;
        self.decoded(n.saturating_mul(TENSOR_BYTES), at)?;
        self.work(n, at)
    }

    /// Accounts for `n` steps before the first is taken.
    pub fn work(&mut self, n: u64, at: At) -> Result<()> {
        self.work = self.work.saturating_add(n);
        at.check(self.work, "max_work", self.limits.max_work)
    }

    fn decoded(&mut self, len: u64, at: At) -> Result<()> {
        self.decoded = self.decoded.saturating_add(len);
        at.check(self.decoded, "max_decoded_len", self.limits.max_decoded_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_allocation_is_an_error() {
        let at = At {
            field: "kv.key",
            offset: 7,
        };
        let err = at.reserve(&mut vec![1u64], usize::MAX).unwrap_err();
        assert_eq!(err.kind, ErrorKind::OutOfMemory { field: "kv.key" });
        assert_eq!(err.to_string(), "no memory for kv.key at byte 7");
    }
}
