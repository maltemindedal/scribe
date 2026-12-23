//! Hand-built tiny GGUF files, and one function that reads them in each way
//! the crate has.

use std::sync::atomic::{AtomicU32, Ordering};

use gguf::{
    Error, ErrorKind, GgmlType, Gguf, GgufFile, GgufHeader, Limits, LoadOptions, MapOptions, card,
};

/// Reads `bytes` as a slice, through a reader, and from a file in owned memory
/// and mapped. All four must agree on the header card or on the error.
pub fn every_way(bytes: &[u8], limits: Limits) -> Result<String, Error> {
    static FILES: AtomicU32 = AtomicU32::new(0);
    let id = FILES.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("scribe-every-way-{}-{id}", std::process::id()));
    std::fs::write(&path, bytes).expect("write a temporary file");

    let slice = Gguf::parse_with(bytes, limits).and_then(|g| card::to_json(&g));
    let reader = GgufHeader::from_reader(bytes, bytes.len() as u64, limits);
    let header = GgufHeader::open_with(&path, limits);
    let owned = LoadOptions {
        limits,
        ..LoadOptions::default()
    };
    let mapped = MapOptions {
        limits,
        ..MapOptions::default()
    };
    let owned = GgufFile::open_with(&path, owned);
    let mapped = GgufFile::map_with(&path, mapped);
    let from_header = |h: Result<GgufHeader, Error>| h.and_then(|h| card::to_json(&h.parsed()?));
    let from_file = |f: Result<GgufFile, Error>| f.and_then(|f| card::to_json(&f.parsed()?));
    for (way, got) in [
        ("reader", from_header(reader)),
        ("header", from_header(header)),
        ("owned", from_file(owned)),
        ("mapped", from_file(mapped)),
    ] {
        assert_eq!(got, slice, "{way} and slice disagree");
    }
    std::fs::remove_file(&path).expect("remove the temporary file");
    slice
}

/// The error for `bytes`, which every way of reading has to give.
pub fn rejected(bytes: &[u8]) -> Error {
    every_way(bytes, Limits::default()).expect_err("file should be rejected")
}

/// Minimal GGUF writer with hooks for producing invalid files.
#[derive(Clone)]
pub struct Builder {
    pub version: u32,
    pub kvs: Vec<Vec<u8>>,
    pub tensors: Vec<Tensor>,
    pub alignment: u64,
    /// Overrides the header counts when set.
    pub n_kv: Option<u64>,
    pub n_tensors: Option<u64>,
}

#[derive(Clone)]
pub struct Tensor {
    pub name: Vec<u8>,
    pub dims: Vec<u64>,
    pub type_id: u32,
    /// `None` = the correct packed offset.
    pub offset: Option<u64>,
    pub data_len: u64,
}

pub fn s(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

pub fn kv(key: &str, type_id: u32, value: &[u8]) -> Vec<u8> {
    let mut out = s(key.as_bytes());
    out.extend_from_slice(&type_id.to_le_bytes());
    out.extend_from_slice(value);
    out
}

pub fn array(elem: u32, len: u64, data: &[u8]) -> Vec<u8> {
    let mut out = elem.to_le_bytes().to_vec();
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(data);
    out
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            version: 3,
            kvs: vec![],
            tensors: vec![],
            alignment: 32,
            n_kv: None,
            n_tensors: None,
        }
    }

    /// A small valid file exercising every value type and two tensors.
    pub fn valid() -> Self {
        let mut b = Self::new();
        b.kvs.push(kv("general.architecture", 8, &s(b"test")));
        b.kvs.push(kv("u8", 0, &[7]));
        b.kvs.push(kv("i8", 1, &[0xff]));
        b.kvs.push(kv("u16", 2, &500u16.to_le_bytes()));
        b.kvs.push(kv("i16", 3, &(-500i16).to_le_bytes()));
        b.kvs.push(kv("u32", 4, &70_000u32.to_le_bytes()));
        b.kvs.push(kv("i32", 5, &(-70_000i32).to_le_bytes()));
        b.kvs.push(kv("f32", 6, &1.5f32.to_le_bytes()));
        b.kvs.push(kv("bool", 7, &[1]));
        b.kvs.push(kv("u64", 10, &(1u64 << 40).to_le_bytes()));
        b.kvs.push(kv("i64", 11, &(-1i64).to_le_bytes()));
        b.kvs.push(kv("f64", 12, &2.25f64.to_le_bytes()));
        let mut strings = s(b"hello");
        strings.extend(s("wörld".as_bytes()));
        strings.extend(s(b""));
        b.kvs.push(kv("tokens", 9, &array(8, 3, &strings)));
        let ints: Vec<u8> = [1i32, -2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.kvs.push(kv("ints", 9, &array(5, 3, &ints)));
        b.kvs.push(kv("empty", 9, &array(6, 0, &[])));
        // 64 x 2 Q8_0 = 4 blocks of 34 bytes = 136 bytes, padded to 160.
        b.tensors.push(Tensor::new("blk.0.w", &[64, 2], 8));
        // 3 f32 = 12 bytes, ends the file.
        b.tensors.push(Tensor::new("norm", &[3], 0));
        b
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&self.version.to_le_bytes());
        let n_tensors = self.n_tensors.unwrap_or(self.tensors.len() as u64);
        out.extend_from_slice(&n_tensors.to_le_bytes());
        out.extend_from_slice(&self.n_kv.unwrap_or(self.kvs.len() as u64).to_le_bytes());
        for kv in &self.kvs {
            out.extend_from_slice(kv);
        }
        let mut offset = 0u64;
        for t in &self.tensors {
            out.extend(s(&t.name));
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.type_id.to_le_bytes());
            out.extend_from_slice(&t.offset.unwrap_or(offset).to_le_bytes());
            offset += t.data_len.next_multiple_of(self.alignment);
        }
        if !self.tensors.is_empty() {
            out.resize(out.len().next_multiple_of(self.alignment as usize), 0);
        }
        let data_start = out.len();
        for (i, t) in self.tensors.iter().enumerate() {
            out.extend((0..t.data_len).map(|j| (i as u64 + j) as u8));
            if i + 1 < self.tensors.len() {
                let pad = out.len() - data_start;
                out.resize(
                    data_start + pad.next_multiple_of(self.alignment as usize),
                    0,
                );
            }
        }
        out
    }

    pub fn kind(&self) -> ErrorKind {
        rejected(&self.build()).kind
    }

    /// Where the tensor-info table ends, before the padding.
    pub fn info_end(&self) -> u64 {
        let kvs: usize = self.kvs.iter().map(Vec::len).sum();
        let info = |t: &Tensor| 8 + t.name.len() + 4 + 8 * t.dims.len() + 4 + 8;
        (24 + kvs + self.tensors.iter().map(info).sum::<usize>()) as u64
    }
}

impl Tensor {
    pub fn new(name: &str, dims: &[u64], type_id: u32) -> Self {
        let ty = GgmlType::from_id(type_id);
        let n: u64 = dims.iter().product();
        let data_len = ty.map_or(0, |t| n / t.block_size() * t.type_size());
        Tensor {
            name: name.as_bytes().to_vec(),
            dims: dims.to_vec(),
            type_id,
            offset: None,
            data_len,
        }
    }
}
