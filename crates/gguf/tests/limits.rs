//! One pair of files per limit: a valid file exactly at it is read, and the
//! same file with one change gives that limit's error. Each file is read as a
//! slice, through a reader, in owned memory and mapped.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test code: a failed unwrap is the test failing"
)]

#[allow(dead_code, reason = "this test needs only part of the module")]
mod builder;

use builder::{Builder, Tensor, array, every_way, kv, rejected, s};
use gguf::card::{WitnessError, json_from_witness, json_from_witness_with};
use gguf::{Error, ErrorKind, Limits};

fn over(offset: u64, field: &'static str, limit: &'static str, needed: u64, max: u64) -> Error {
    Error {
        offset,
        kind: ErrorKind::LimitExceeded {
            field,
            limit,
            needed,
            max,
        },
    }
}

/// `at` is read under `limits`. `past` is a valid file too, but gives `error`.
#[track_caller]
fn check(limits: Limits, at: &Builder, past: &Builder, error: Error) {
    every_way(&at.build(), limits).expect("the file at the limit");
    every_way(&past.build(), Limits::default()).expect("the changed file is valid");
    assert_eq!(every_way(&past.build(), limits), Err(error));
}

#[test]
fn the_defaults_are_the_documented_ones() {
    assert_eq!(
        Limits::default(),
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
    );
}

#[test]
fn header_bytes() {
    // Without tensors the header ends with the last value.
    let mut at = Builder::new();
    at.kvs.push(kv("k", 8, &s(b"four")));
    let mut past = Builder::new();
    past.kvs.push(kv("k", 8, &s(b"four.")));
    let len = at.info_end();
    let limits = Limits {
        max_header_len: len,
        ..Limits::default()
    };
    let error = over(len - 4, "kv.value", "max_header_len", len + 1, len);
    check(limits, &at, &past, error);

    // With tensors it ends where their data starts.
    let file = Builder::valid();
    let data = file.info_end().next_multiple_of(32);
    assert_ne!(data, file.info_end());
    let read = |max_header_len| {
        let limits = Limits {
            max_header_len,
            ..Limits::default()
        };
        every_way(&file.build(), limits)
    };
    read(data).unwrap();
    assert_eq!(
        read(data - 1),
        Err(over(
            file.info_end(),
            "data.padding",
            "max_header_len",
            data,
            data - 1
        ))
    );
}

#[test]
fn metadata_pairs() {
    let at = Builder::valid();
    let mut past = at.clone();
    past.kvs.push(kv("one more", 0, &[1]));
    let limits = Limits {
        max_kvs: 15,
        ..Limits::default()
    };
    let error = over(16, "header.kv_count", "max_kvs", 16, 15);
    check(limits, &at, &past, error);
}

#[test]
fn tensors() {
    let at = Builder::valid();
    let mut past = at.clone();
    past.tensors.push(Tensor::new("one more", &[1], 0));
    let limits = Limits {
        max_tensors: 2,
        ..Limits::default()
    };
    let error = over(8, "header.tensor_count", "max_tensors", 3, 2);
    check(limits, &at, &past, error);
}

#[test]
fn string_bytes() {
    const MAX: usize = 30;
    let limits = Limits {
        max_string_len: MAX as u64,
        ..Limits::default()
    };
    let start = Builder::valid().info_end();
    let kvs_end = 24 + Builder::valid().kvs.iter().map(Vec::len).sum::<usize>() as u64;
    let with = |text: &str| -> [Builder; 4] {
        [0, 1, 2, 3].map(|place| {
            let mut b = Builder::valid();
            match place {
                0 => b.kvs.push(kv(text, 0, &[1])),
                1 => b.kvs.push(kv("k", 8, &s(text.as_bytes()))),
                2 => b.kvs.push(kv("k", 9, &array(8, 1, &s(text.as_bytes())))),
                _ => b.tensors.push(Tensor::new(text, &[1], 0)),
            }
            b
        })
    };
    let at = with(&"x".repeat(MAX));
    let past = with(&"x".repeat(MAX + 1));
    // The offset is that of the length in front of the string.
    let expected = [
        (kvs_end, "kv.key"),
        (kvs_end + 8 + 1 + 4, "kv.value"),
        (kvs_end + 8 + 1 + 4 + 4 + 8, "kv.array_string"),
        (start, "tensor.name"),
    ];
    for ((at, past), (offset, field)) in at.iter().zip(&past).zip(expected) {
        let error = over(offset, field, "max_string_len", MAX as u64 + 1, MAX as u64);
        check(limits, at, past, error);
    }
}

/// A pair counts as 256 bytes and a tensor as 576.
#[test]
fn decoded_bytes() {
    let at = Builder::valid();
    let max = 15 * 256 + 2 * 576;
    let limits = Limits {
        max_decoded_len: max,
        ..Limits::default()
    };
    let mut past = at.clone();
    past.tensors.push(Tensor::new("one more", &[1], 0));
    let error = over(8, "header.tensor_count", "max_decoded_len", max + 576, max);
    check(limits, &at, &past, error);

    let limits = Limits {
        max_decoded_len: 256,
        ..Limits::default()
    };
    let mut at = Builder::new();
    at.kvs.push(kv("a", 0, &[1]));
    let mut past = at.clone();
    past.kvs.push(kv("b", 0, &[1]));
    let error = over(16, "header.kv_count", "max_decoded_len", 512, 256);
    check(limits, &at, &past, error);
}

/// Every pair, every tensor and every string of an array is one step.
#[test]
fn parsing_work() {
    let at = Builder::valid();
    let limits = Limits {
        max_work: 15 + 3 + 2,
        ..Limits::default()
    };

    let mut past = at.clone();
    past.tensors.push(Tensor::new("one more", &[1], 0));
    let error = over(8, "header.tensor_count", "max_work", 21, 20);
    check(limits, &at, &past, error);

    // Four strings in the last pair instead of the three before it.
    let mut at = Builder::new();
    at.kvs.push(kv("k", 9, &array(8, 3, &s(b"").repeat(3))));
    let mut past = Builder::new();
    past.kvs.push(kv("k", 9, &array(8, 4, &s(b"").repeat(4))));
    let limits = Limits {
        max_work: 4,
        ..Limits::default()
    };
    let error = over(24 + 8 + 1 + 4 + 4, "kv.array_len", "max_work", 5, 4);
    check(limits, &at, &past, error);

    // The metadata alone.
    let mut past = Builder::new();
    for key in ["a", "b", "c", "d", "e"] {
        past.kvs.push(kv(key, 0, &[1]));
    }
    let error = over(16, "header.kv_count", "max_work", 5, 4);
    check(limits, &at, &past, error);
}

#[test]
fn card_bytes() {
    let at = Builder::valid();
    let len = every_way(&at.build(), Limits::default()).unwrap().len() as u64;
    let limits = Limits {
        max_card_len: len,
        ..Limits::default()
    };
    let mut past = at.clone();
    past.kvs[0] = kv("general.architecture", 8, &s(b"test1"));
    check(
        limits,
        &at,
        &past,
        over(0, "card", "max_card_len", len + 1, len),
    );
}

/// This limit cuts a name in an error short. It does not reject a file.
#[test]
fn quoted_names() {
    let quoted = |name: &str, max_quoted_len| {
        let mut b = Builder::new();
        b.kvs.push(kv(name, 0, &[1]));
        b.kvs.push(kv(name, 0, &[1]));
        let limits = Limits {
            max_quoted_len,
            ..Limits::default()
        };
        match every_way(&b.build(), limits).unwrap_err().kind {
            ErrorKind::DuplicateKey(name) => name,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(quoted("abcd", 4), "abcd");
    assert_eq!(quoted("abcde", 4), "abcd...");
    // `ü` takes the fourth and the fifth byte, so it goes too.
    assert_eq!(quoted("abcü", 5), "abcü");
    assert_eq!(quoted("abcü", 4), "abc...");
    assert_eq!(quoted("abc", 0), "...");

    // The length in this error is that of the whole name.
    let mut b = Builder::valid();
    b.tensors[1].name = b"n".repeat(1000);
    let err = rejected(&b.build());
    let name = format!("{}...", "n".repeat(256));
    assert_eq!(
        err.kind,
        ErrorKind::TensorNameTooLong {
            name: name.clone(),
            len: 1000
        }
    );
    let want = format!("tensor name '{name}' is 1000 bytes, max is 63");
    assert!(err.to_string().ends_with(&want), "{err}");
}

/// Every error with a key or name from the file cuts it.
#[test]
fn every_error_cuts_the_name_it_quotes() {
    let limits = Limits {
        max_quoted_len: 1,
        ..Limits::default()
    };
    let with_kv = |type_id, value: &[u8]| {
        let mut b = Builder::new();
        b.kvs.push(kv("kkk", type_id, value));
        b
    };
    let with_tensor = |dims: &[u64], type_id, offset| {
        let mut b = Builder::new();
        let mut t = Tensor::new("ttt", &[1], 0);
        (t.dims, t.type_id, t.offset) = (dims.to_vec(), type_id, offset);
        b.tensors.push(t);
        b
    };
    let mut twice = with_tensor(&[1], 0, None);
    twice.tensors.push(twice.tensors[0].clone());
    // Its size fits in a `u64`, but its end does not.
    let huge = with_tensor(&[(1 << 62) - 1, 1], 0, None);
    for (b, kind) in [
        (with_kv(99, &[]), "InvalidValueType"),
        (with_kv(7, &[2]), "InvalidBool"),
        (with_kv(9, &array(9, 0, &[])), "NestedArray"),
        (with_kv(9, &array(0, 1 << 31, &[])), "ArrayTooLong"),
        (twice, "DuplicateTensorName"),
        (with_tensor(&[1; 5], 0, None), "TooManyDims"),
        (with_tensor(&[1 << 63], 0, None), "DimOutOfRange"),
        (with_tensor(&[1 << 62, 4], 0, None), "ShapeOverflow"),
        (with_tensor(&[1 << 62], 0, None), "ShapeOverflow"),
        (with_tensor(&[1], 99, None), "UnknownGgmlType"),
        (with_tensor(&[1], 8, None), "RowNotBlockAligned"),
        (with_tensor(&[1], 0, Some(32)), "TensorOffsetMismatch"),
        (with_tensor(&[1 << 20], 0, None), "TensorDataOutOfBounds"),
        (huge, "TensorDataOutOfBounds"),
    ] {
        let got = format!("{:?}", every_way(&b.build(), limits).unwrap_err().kind);
        assert!(got.starts_with(kind), "{got}, not {kind}");
        let cut = got.contains("\"k...\"") || got.contains("\"t...\"");
        assert!(cut, "{got}");
    }
}

#[test]
fn a_limit_error_is_not_a_format_error() {
    let mut b = Builder::new();
    for i in 0..4097 {
        b.kvs.push(kv(&format!("key.{i}"), 0, &[1]));
    }
    // `rejected` uses the defaults, in every way of reading.
    assert_eq!(
        rejected(&b.build()).to_string(),
        "header.kv_count needs 4097, over the limit max_kvs = 4096, at byte 16"
    );
}

/// A count or length that the file cannot hold is a format error, whatever
/// the limits are.
#[test]
fn an_impossible_file_is_a_format_error_first() {
    let limits = Limits {
        max_header_len: 24,
        max_kvs: 0,
        max_tensors: 0,
        max_string_len: 0,
        max_decoded_len: 0,
        max_work: 0,
        max_card_len: 0,
        max_quoted_len: 0,
    };
    let kind = |b: &Builder| every_way(&b.build(), limits).unwrap_err().kind;
    let mut b = Builder::new();
    b.n_kv = Some(u64::MAX);
    assert!(matches!(kind(&b), ErrorKind::CountTooLarge { .. }));
    b.n_kv = None;
    b.n_tensors = Some(u64::MAX);
    assert!(matches!(kind(&b), ErrorKind::CountTooLarge { .. }));
    let limits = Limits {
        max_header_len: 60,
        max_string_len: 1,
        ..Limits::default()
    };
    let mut b = Builder::new();
    b.kvs.push(kv("k", 8, &1000u64.to_le_bytes()));
    assert!(matches!(
        every_way(&b.build(), limits).unwrap_err().kind,
        ErrorKind::Truncated {
            field: "kv.value",
            ..
        }
    ));
}

/// The same for a witness.
#[test]
fn an_impossible_witness_is_a_format_error_first() {
    let limits = Limits {
        max_kvs: 0,
        max_tensors: 0,
        max_string_len: 0,
        max_decoded_len: 0,
        max_work: 0,
        ..Limits::default()
    };
    let one = Limits {
        max_kvs: 1,
        max_decoded_len: 256,
        max_work: 1,
        ..limits
    };
    let no_kvs = witness(&[], &[]);
    let kv_count = 4 + 3 * 8;
    let mut kvs = no_kvs.clone();
    kvs[kv_count..kv_count + 8].fill(0xff);
    let mut tensors = no_kvs;
    tensors[kv_count + 8..].fill(0xff);
    let mut string = witness(&[kv("k", 0, &[1])], &[]);
    string[kv_count + 8..kv_count + 16].fill(0xff);
    let mut array = witness(&[witness_strings("", 0)], &[]);
    // The length, and how many elements follow.
    let len = kv_count + 8 + 8 + 4 + 4;
    array[len..len + 16].fill(0xff);
    for (bytes, limits) in [
        (kvs, limits),
        (tensors, limits),
        (string, one),
        (array, one),
    ] {
        assert_eq!(
            json_from_witness_with(&bytes, limits),
            Err(WitnessError::Invalid {
                reason: "truncated"
            })
        );
    }
}

/// Metadata of one witness, already encoded, and its tensor names.
fn witness(metas: &[Vec<u8>], tensors: &[&str]) -> Vec<u8> {
    let mut out = b"SWR1".to_vec();
    for n in [3, 32, 0, metas.len() as u64] {
        out.extend(n.to_le_bytes());
    }
    out.extend(metas.concat());
    out.extend((tensors.len() as u64).to_le_bytes());
    for name in tensors {
        out.extend(s(name.as_bytes()));
        out.extend(1u64.to_le_bytes()); // n_dims
        out.extend(1u64.to_le_bytes());
        out.extend(0u32.to_le_bytes()); // f32
        out.extend(0u64.to_le_bytes()); // offset
    }
    out
}

fn witness_strings(key: &str, n: u64) -> Vec<u8> {
    let mut value = array(8, n, &n.to_le_bytes());
    value.extend(s(b"").repeat(n as usize));
    value.extend(0u64.to_le_bytes()); // digest
    kv(key, 9, &value)
}

#[test]
fn a_witness_has_the_same_limits() {
    let d = Limits::default();
    let one = witness(&[kv("k", 0, &[1])], &["t"]);
    let len = one.len() as u64;
    let card = json_from_witness(&one).unwrap().len() as u64;
    let strings = |n| witness(&[witness_strings("k", n)], &[]);
    let two_kvs = witness(&[kv("k", 0, &[1]), kv("l", 0, &[1])], &["t"]);
    let two_tensors = witness(&[kv("k", 0, &[1])], &["t", "u"]);
    let long_key = witness(&[kv("kk", 0, &[1])], &["t"]);
    let long_name = witness(&[kv("k", 0, &[1])], &["tt"]);
    let long_value = witness(&[kv("k", 8, &s(b"tt"))], &[]);
    let kv_count = 4 + 3 * 8;
    let tensor_count = kv_count + 8 + 8 + 1 + 4 + 1;
    let array_len = kv_count + 8 + 8 + 1 + 4 + 4;
    for (limits, at, past, error) in [
        (
            Limits {
                max_header_len: len,
                ..d
            },
            &one,
            &long_key,
            over(0, "witness", "max_header_len", len + 1, len),
        ),
        (
            Limits { max_kvs: 1, ..d },
            &one,
            &two_kvs,
            over(kv_count, "witness.kv_count", "max_kvs", 2, 1),
        ),
        (
            Limits {
                max_tensors: 1,
                ..d
            },
            &one,
            &two_tensors,
            over(tensor_count, "witness.tensor_count", "max_tensors", 2, 1),
        ),
        (
            Limits {
                max_string_len: 1,
                ..d
            },
            &one,
            &long_key,
            over(kv_count + 8, "witness.string", "max_string_len", 2, 1),
        ),
        (
            Limits {
                max_string_len: 1,
                ..d
            },
            &one,
            &long_name,
            over(tensor_count + 8, "witness.string", "max_string_len", 2, 1),
        ),
        (
            Limits {
                max_string_len: 1,
                ..d
            },
            &one,
            &long_value,
            over(
                kv_count + 8 + 8 + 1 + 4,
                "witness.string",
                "max_string_len",
                2,
                1,
            ),
        ),
        (
            Limits {
                max_decoded_len: 256 + 576,
                ..d
            },
            &one,
            &two_tensors,
            over(
                tensor_count,
                "witness.tensor_count",
                "max_decoded_len",
                1408,
                832,
            ),
        ),
        (
            Limits { max_work: 4, ..d },
            &strings(3),
            &strings(4),
            over(array_len, "witness.array_len", "max_work", 5, 4),
        ),
        (
            Limits {
                max_card_len: card,
                ..d
            },
            &one,
            &long_key,
            over(0, "card", "max_card_len", card + 1, card),
        ),
    ] {
        json_from_witness_with(at, limits).expect("the witness at the limit");
        json_from_witness(past).expect("the changed witness is valid");
        match json_from_witness_with(past, limits) {
            Err(WitnessError::Limit(got)) => assert_eq!(got, error),
            other => panic!("{other:?}, not {error:?}"),
        }
    }
    let over = json_from_witness_with(&two_kvs, Limits { max_kvs: 1, ..d }).unwrap_err();
    assert_eq!(
        over.to_string(),
        "witness.kv_count needs 2, over the limit max_kvs = 1, at byte 28"
    );
}
