//! The reference dump format: a directory of raw little-endian `f32` files
//! plus an `index.tsv` naming them.
//!
//! Each index line is `name<TAB>ggml_type<TAB>ne0,ne1,ne2,ne3<TAB>file`,
//! with dimensions in ggml order (`ne0` varies fastest). `ggml_type` records
//! the type the tensor had in the engine that wrote it; the file always holds `f32`.
//! Logits are the tensor `logits` with `ne0 = n_vocab`, `ne1 = n_tokens` and
//! `ne2 = ne3 = 1`.
//!
//! The reader refuses evidence that cannot be compared: a name that is empty
//! or used twice, a zero or overflowing shape, a file of another size than its
//! shape, and a value that is NaN or infinite. Only [`Dump::read_any`] returns
//! such a value.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// The largest `index.tsv` that is read. The Qwen3-0.6B index, with 395
/// lines, is under 20 KB.
const MAX_INDEX_BYTES: u64 = 16 << 20;

/// One line of `index.tsv`, as [`parse_index`] checked it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub ggml_type: String,
    pub ne: [usize; 4],
    pub file: String,
    /// The size of `file` that `ne` needs. Set when `ne` is checked, so a
    /// caller that changes `ne` does not change what is read.
    bytes: u64,
}

/// A tensor read from a dump.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub ne: [usize; 4],
    pub data: Vec<f32>,
}

#[derive(Debug)]
pub enum DumpError {
    Io(PathBuf, io::Error),
    /// An `index.tsv` line that breaks a rule. `name` is `None` when the line
    /// has no usable name.
    Index {
        line: usize,
        name: Option<String>,
        reason: IndexError,
    },
    /// `index.tsv` is over 16 MiB.
    IndexTooLarge(PathBuf),
    Missing(String),
    /// The file does not have the number of bytes its shape needs.
    Size {
        name: String,
        expected: u64,
        actual: u64,
    },
    /// A value that is NaN or infinite.
    NonFinite {
        name: String,
        index: usize,
        value: f32,
    },
}

/// The rule an `index.tsv` line breaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexError {
    /// Not four tab-separated fields.
    Fields,
    EmptyName,
    DuplicateName {
        first_line: usize,
    },
    /// A dimension that is not a number, or does not fit in `usize`.
    Dimension,
    /// Not four dimensions.
    DimensionCount,
    ZeroDimension {
        axis: usize,
    },
    /// The element count or the size in bytes overflows.
    TooLarge,
    /// `logits` that are not `[n_vocab, n_tokens, 1, 1]` with at least two
    /// tokens in the vocabulary. Over one token every softmax is 1, so any two
    /// dumps would agree.
    LogitsAxes,
    /// The file is not a plain name inside the dump directory.
    File,
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::Fields => write!(f, "expected 4 tab-separated fields"),
            IndexError::EmptyName => write!(f, "the tensor name is empty"),
            IndexError::DuplicateName { first_line } => {
                write!(f, "the name is already used on line {first_line}")
            }
            IndexError::Dimension => write!(f, "a dimension is not a number that fits in usize"),
            IndexError::DimensionCount => write!(f, "expected 4 dimensions"),
            IndexError::ZeroDimension { axis } => write!(f, "dimension ne{axis} is zero"),
            IndexError::TooLarge => write!(f, "the size of the shape in bytes overflows"),
            IndexError::LogitsAxes => write!(
                f,
                "logits need the shape n_vocab,n_tokens,1,1 with n_vocab at least 2"
            ),
            IndexError::File => {
                write!(f, "file must be a plain name inside the dump directory")
            }
        }
    }
}

impl fmt::Display for DumpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DumpError::Io(p, e) => write!(f, "dump: {}: {e}", p.display()),
            DumpError::Index { line, name, reason } => {
                write!(f, "dump: index.tsv line {line}: ")?;
                if let Some(name) = name {
                    write!(f, "`{name}`: ")?;
                }
                write!(f, "{reason}")
            }
            DumpError::IndexTooLarge(p) => {
                write!(f, "dump: {} is over {MAX_INDEX_BYTES} bytes", p.display())
            }
            DumpError::Missing(name) => write!(f, "dump: no tensor named `{name}`"),
            DumpError::Size {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "dump: `{name}` has {actual} bytes, its shape needs {expected}"
                )
            }
            DumpError::NonFinite { name, index, value } => {
                write!(f, "dump: `{name}` value {index} is {value}")
            }
        }
    }
}

impl std::error::Error for DumpError {}

/// An opened dump directory.
#[derive(Debug, Clone)]
pub struct Dump {
    pub dir: PathBuf,
    pub entries: Vec<Entry>,
}

impl Dump {
    pub fn open(dir: impl AsRef<Path>) -> Result<Dump, DumpError> {
        let dir = dir.as_ref().to_path_buf();
        let path = dir.join("index.tsv");
        // One byte over the limit is enough to tell that the file is too large.
        let bytes = match read_at_most(&path, MAX_INDEX_BYTES + 1) {
            Ok(bytes) if bytes.len() as u64 > MAX_INDEX_BYTES => {
                return Err(DumpError::IndexTooLarge(path));
            }
            Ok(bytes) => bytes,
            Err(e) => return Err(DumpError::Io(path, e)),
        };
        let text = String::from_utf8(bytes)
            .map_err(|e| DumpError::Io(path, io::Error::new(io::ErrorKind::InvalidData, e)))?;
        let entries = parse_index(&text)?;
        Ok(Dump { dir, entries })
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Reads a tensor and refuses a value that is NaN or infinite.
    pub fn read(&self, name: &str) -> Result<Tensor, DumpError> {
        let tensor = self.read_any(name)?;
        if let Some(index) = tensor.data.iter().position(|v| !v.is_finite()) {
            return Err(DumpError::NonFinite {
                name: name.to_string(),
                index,
                value: tensor.data[index],
            });
        }
        Ok(tensor)
    }

    /// Reads a tensor that may hold NaN or infinity, for a caller that counts
    /// them as wrong results.
    pub fn read_any(&self, name: &str) -> Result<Tensor, DumpError> {
        let entry = self
            .entry(name)
            .ok_or_else(|| DumpError::Missing(name.to_string()))?;
        let path = self.dir.join(&entry.file);
        let size_error = |actual| DumpError::Size {
            name: name.to_string(),
            expected: entry.bytes,
            actual,
        };
        let on_disk = match fs::metadata(&path) {
            Ok(m) => m.len(),
            Err(e) => return Err(DumpError::Io(path, e)),
        };
        if on_disk != entry.bytes {
            return Err(size_error(on_disk));
        }
        let bytes = read_at_most(&path, entry.bytes).map_err(|e| DumpError::Io(path, e))?;
        // The file can have shrunk since `metadata`.
        if bytes.len() as u64 != entry.bytes {
            return Err(size_error(bytes.len() as u64));
        }
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Tensor { ne: entry.ne, data })
    }
}

fn read_at_most(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit).read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub fn parse_index(text: &str) -> Result<Vec<Entry>, DumpError> {
    let mut entries = Vec::new();
    let mut lines_by_name = HashMap::new();
    for (i, text) in text.lines().enumerate() {
        if text.is_empty() {
            continue;
        }
        let line = i + 1;
        let fields: Vec<&str> = text.split('\t').collect();
        let [name, ggml_type, dims, file] = fields[..] else {
            return Err(DumpError::Index {
                line,
                name: None,
                reason: IndexError::Fields,
            });
        };
        let bad = |reason| DumpError::Index {
            line,
            name: (!name.is_empty()).then(|| name.to_string()),
            reason,
        };
        if name.is_empty() {
            return Err(bad(IndexError::EmptyName));
        }
        if let Some(first_line) = lines_by_name.insert(name, line) {
            return Err(bad(IndexError::DuplicateName { first_line }));
        }
        let (ne, bytes) = parse_shape(name, dims).map_err(bad)?;
        if file.contains('/') || file.contains("..") {
            return Err(bad(IndexError::File));
        }
        entries.push(Entry {
            name: name.to_string(),
            ggml_type: ggml_type.to_string(),
            ne,
            file: file.to_string(),
            bytes,
        });
    }
    Ok(entries)
}

/// The dimensions of the tensor `name` and the size in bytes of its `f32`s.
fn parse_shape(name: &str, dims: &str) -> Result<([usize; 4], u64), IndexError> {
    let dims: Vec<usize> = dims
        .split(',')
        .map(|d| d.parse().map_err(|_| IndexError::Dimension))
        .collect::<Result<_, _>>()?;
    let ne: [usize; 4] = dims.try_into().map_err(|_| IndexError::DimensionCount)?;
    if let Some(axis) = ne.iter().position(|&d| d == 0) {
        return Err(IndexError::ZeroDimension { axis });
    }
    // In `usize`, so that a tensor that fits the address space is the largest.
    let bytes = ne
        .iter()
        .try_fold(size_of::<f32>(), |n, &d| n.checked_mul(d))
        .ok_or(IndexError::TooLarge)?;
    if name == "logits" && (ne[0] < 2 || ne[2] != 1 || ne[3] != 1) {
        return Err(IndexError::LogitsAxes);
    }
    Ok((ne, bytes as u64))
}

/// Writes a dump one tensor at a time, so that a long run does not hold all of
/// them: 1,000 positions of Qwen3-0.6B are 4.3 GB.
///
/// The index is written last, under another name, and then renamed. Until
/// [`finish`](Self::finish) has all of it on disk the directory has none, so a run
/// that stops half way leaves nothing that opens as a dump.
#[derive(Debug)]
pub struct Writer {
    dir: PathBuf,
    index: String,
}

impl Writer {
    /// Creates `dir` if needed, and removes the index of an earlier dump in it.
    pub fn create(dir: impl AsRef<Path>) -> io::Result<Writer> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        match fs::remove_file(dir.join("index.tsv")) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let index = String::new();
        Ok(Writer { dir, index })
    }

    /// Writes one tensor. `ne` is in ggml order and `data` has to fill it.
    pub fn add(&mut self, name: &str, ne: [usize; 4], data: &[f32]) -> io::Result<()> {
        let size = ne.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if size != Some(data.len()) {
            let len = data.len();
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{name}` has {len} values, which do not fill {ne:?}"),
            ));
        }
        let file = format!("{name}.f32");
        let write = || {
            let mut out = BufWriter::new(File::create(self.dir.join(&file))?);
            for v in data {
                out.write_all(&v.to_le_bytes())?;
            }
            out.flush()
        };
        write().map_err(|e| in_file(&file, e))?;
        let [a, b, c, d] = ne;
        self.index
            .push_str(&format!("{name}\tf32\t{a},{b},{c},{d}\t{file}\n"));
        Ok(())
    }

    /// Writes the index, which makes the directory a dump.
    pub fn finish(self) -> io::Result<()> {
        let partial = "index.tsv.partial";
        let path = self.dir.join(partial);
        fs::write(&path, self.index).map_err(|e| in_file(partial, e))?;
        fs::rename(path, self.dir.join("index.tsv")).map_err(|e| in_file("index.tsv", e))
    }
}

/// Says which file of the dump an error is about.
fn in_file(file: &str, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{file}: {e}"))
}

/// Writes `tensors` as a dump in `dir`, in the format [`Dump::open`] reads.
pub fn write(dir: impl AsRef<Path>, tensors: &[(&str, &Tensor)]) -> io::Result<()> {
    let mut writer = Writer::create(dir)?;
    for (name, t) in tensors {
        writer.add(name, t.ne, &t.data)?;
    }
    writer.finish()
}
