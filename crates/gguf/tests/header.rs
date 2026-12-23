//! What [`GgufHeader`] reads, and what it does not hand out.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::io::{self, Read};

#[allow(dead_code, reason = "this test needs only part of the module")]
mod builder;

use builder::{Builder, Tensor, array, kv, s};
use gguf::{Error, ErrorKind, Gguf, GgufHeader, Limits};
use kernels::BlockQ8_0;

/// Counts the bytes it hands out. A call returns at most `most` of them, and
/// every third call is interrupted.
struct Counting<'a> {
    data: &'a [u8],
    most: usize,
    read: u64,
    calls: u64,
}

impl<'a> Counting<'a> {
    fn new(data: &'a [u8], most: usize) -> Self {
        Counting {
            data,
            most,
            read: 0,
            calls: 0,
        }
    }
}

impl Read for Counting<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.calls.is_multiple_of(3) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let n = self.data.len().min(buf.len()).min(self.most);
        let (now, rest) = self.data.split_at(n);
        buf[..n].copy_from_slice(now);
        self.data = rest;
        self.read += n as u64;
        Ok(n)
    }
}

fn read(reader: &mut Counting<'_>, file_len: usize) -> Result<GgufHeader, Error> {
    GgufHeader::from_reader(reader, file_len as u64, Limits::default())
}

/// 1 MiB of tensor data after the header.
fn with_payload(mut b: Builder) -> Builder {
    b.tensors.push(Tensor::new("payload", &[1 << 18], 0));
    b
}

#[test]
fn inspection_reads_exactly_the_header() {
    let mut big = Builder::valid();
    let words: Vec<u8> = (0..50_000)
        .flat_map(|i| s(format!("word {i}").as_bytes()))
        .collect();
    big.kvs.push(kv("words", 9, &array(8, 50_000, &words)));
    let numbers: Vec<u8> = (0..50_000u32).flat_map(u32::to_le_bytes).collect();
    big.kvs.push(kv("numbers", 9, &array(4, 50_000, &numbers)));
    big.kvs
        .push(kv("text", 8, &s("x".repeat(100_000).as_bytes())));
    for i in 0..500 {
        big.tensors.push(Tensor::new(&format!("t.{i}"), &[1, 1], 0));
    }
    for (b, most) in [
        (with_payload(Builder::valid()), 7),
        (with_payload(big), usize::MAX),
    ] {
        let bytes = b.build();
        let mut reader = Counting::new(&bytes, most);
        let header = read(&mut reader, bytes.len()).unwrap();
        // Not one byte of the padding or of the tensor data.
        assert_eq!(reader.read, b.info_end());
        if most == usize::MAX {
            assert!(reader.calls < 200, "{} calls", reader.calls);
        }

        let seen = header.parsed().unwrap();
        let whole = Gguf::parse(&bytes).unwrap();
        assert_eq!(seen.kvs(), whole.kvs());
        assert_eq!(seen.tensors(), whole.tensors());
        assert_eq!(seen.tensor_data_offset(), whole.tensor_data_offset());
    }
}

/// The read-ahead stops at the limit too.
#[test]
fn it_reads_nothing_past_the_header_limit() {
    let mut b = with_payload(Builder::valid());
    b.n_tensors = Some(40_000);
    let bytes = b.build();
    let limits = Limits {
        max_header_len: b.info_end() + 10,
        ..Limits::default()
    };
    let mut reader = Counting::new(&bytes, usize::MAX);
    GgufHeader::from_reader(&mut reader, bytes.len() as u64, limits).unwrap_err();
    assert!(reader.read <= limits.max_header_len, "{}", reader.read);
}

/// Counts that fit in the file but not in the header. The reader asks for no
/// more than 64 KiB past the byte that is wrong.
#[test]
fn a_header_with_wrong_counts_does_not_make_it_read_the_weights() {
    let mut kvs = with_payload(Builder::valid());
    kvs.n_kv = Some(4000);
    let mut tensors = with_payload(Builder::valid());
    tensors.n_tensors = Some(40_000);
    for b in [kvs, tensors] {
        let bytes = b.build();
        let mut reader = Counting::new(&bytes, usize::MAX);
        let err = read(&mut reader, bytes.len()).unwrap_err();
        assert_eq!(err, Gguf::parse(&bytes).unwrap_err());
        assert!(
            reader.read <= b.info_end() + (64 << 10) + 1024,
            "{} bytes read",
            reader.read
        );
    }
}

#[test]
fn a_header_describes_tensors_but_does_not_hand_out_their_bytes() {
    let bytes = Builder::valid().build();
    let header = GgufHeader::from_reader(&bytes[..], bytes.len() as u64, Limits::default());
    let header = header.unwrap();
    let seen = header.parsed().unwrap();
    let w = seen.tensor("blk.0.w").unwrap();
    assert_eq!((w.offset, w.size), (0, 136));
    let refused = |name: &str| ErrorKind::HeaderOnly { name: name.into() };
    let err = seen.tensor_bytes("blk.0.w").unwrap_err();
    assert_eq!(err.kind, refused("blk.0.w"));
    assert_eq!(
        err.to_string(),
        "the data of tensor 'blk.0.w' was not read, only the header"
    );
    let err = seen.tensor_blocks::<BlockQ8_0>("blk.0.w").unwrap_err();
    assert_eq!(err.kind, refused("blk.0.w"));
    let err = seen.tensor_bytes("missing").unwrap_err();
    let missing = "missing".to_owned();
    assert_eq!(err.kind, ErrorKind::UnknownTensor { name: missing });
}

#[test]
fn offsets_are_checked_against_the_length_of_the_file() {
    let b = with_payload(Builder::valid());
    let bytes = b.build();
    let header = &bytes[..b.info_end() as usize];
    // The reader has only the header, so the length is all there is to check.
    let read = |file_len| GgufHeader::from_reader(header, file_len, Limits::default());
    read(bytes.len() as u64).unwrap();
    read(bytes.len() as u64 + 1).unwrap();
    assert_eq!(
        read(bytes.len() as u64 - 1).unwrap_err().kind,
        ErrorKind::TensorDataOutOfBounds {
            name: "payload".into()
        }
    );
}

#[test]
fn a_reader_that_ends_early_is_a_short_read() {
    let b = Builder::valid();
    let bytes = b.build();
    for len in 0..b.info_end() as usize {
        let mut reader = Counting::new(&bytes[..len], 5);
        let err = read(&mut reader, bytes.len()).unwrap_err();
        assert_eq!(
            err.kind,
            ErrorKind::ShortRead {
                expected: bytes.len() as u64,
                read: len as u64
            },
            "{len}"
        );
    }
}

#[test]
fn a_failed_read_is_an_io_error() {
    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("broken"))
        }
    }
    let err = GgufHeader::from_reader(Broken, 100, Limits::default()).unwrap_err();
    assert_eq!(err.to_string(), "reading the header: broken");
}

#[test]
fn a_directory_is_not_a_file() {
    let dir = std::env::temp_dir();
    let err = GgufHeader::open(&dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("opening {}: not a regular file", dir.display())
    );
}
