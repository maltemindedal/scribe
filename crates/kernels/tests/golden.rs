//! The conversions and dequantisers against numpy and gguf-py. The fixtures
//! come from `tools/dequant_goldens.py`; `tests/golden/README.md` describes
//! them. Q8_K is absent because gguf-py cannot read it.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a failed step fails the test"
)]

use kernels::scalar::{dequantize_row, f16_to_f32, f32_to_f16};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// The types in the fixtures, and their ggml ids.
const TYPES: [(&str, u32); 13] = [
    ("F32", 0),
    ("F16", 1),
    ("BF16", 30),
    ("Q4_0", 2),
    ("Q4_1", 3),
    ("Q5_0", 6),
    ("Q5_1", 7),
    ("Q8_0", 8),
    ("Q2_K", 10),
    ("Q3_K", 11),
    ("Q4_K", 12),
    ("Q5_K", 13),
    ("Q6_K", 14),
];

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn committed() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("tests/golden")
}

fn fnv1a64(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[track_caller]
fn assert_digest(name: &str, bytes: impl Iterator<Item = u8>) {
    let path = committed().join(name).with_extension("fnv1a64");
    let want = std::fs::read_to_string(path).unwrap();
    assert_eq!(format!("{:016x}\n", fnv1a64(bytes)), want, "{name}");
}

#[test]
fn f16_to_f32_matches_numpy_on_every_pattern() {
    let values = (0..=u16::MAX).map(f16_to_f32);
    assert_digest("f16_to_f32", values.flat_map(|v| v.to_bits().to_le_bytes()));
}

#[test]
fn f32_to_f16_matches_numpy_at_every_rounding_boundary() {
    // An f16 keeps at most 10 mantissa bits, so every tie has 12 zero bits at
    // the end, and these are its neighbours too.
    let inputs = (0..1u32 << 20).flat_map(|high| [0, 1, 0xfff].map(|low| high << 12 | low));
    let halves = inputs.map(|bits| {
        let value = f32::from_bits(bits);
        let half = f32_to_f16(value);
        // numpy's NaN payload depends on the machine.
        if value.is_nan() && half & 0x7fff > 0x7c00 {
            0x7e00
        } else {
            half
        }
    });
    assert_digest("f32_to_f16", halves.flat_map(u16::to_le_bytes));
}

#[test]
fn dequantize_row_matches_gguf_py() {
    let other = std::env::var_os("SCRIBE_DEQUANT_GOLDENS").map(PathBuf::from);
    let dir = other.clone().unwrap_or_else(committed);
    let mut seen = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).expect("read the golden directory") {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "blocks") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let (_, name) = stem.rsplit_once('.').expect("<source>.<type>.blocks");
        let &(_, id) = TYPES.iter().find(|t| t.0 == name).expect(&stem);
        let blocks = std::fs::read(&path).unwrap();
        let want = std::fs::read(path.with_extension("f32")).expect(&stem);
        let (want, rest) = want.as_chunks::<4>();
        assert!(!want.is_empty() && rest.is_empty(), "{stem}: bad fixture");

        #[expect(clippy::disallowed_methods, reason = "`want` is as long and in memory")]
        let mut got = vec![0.0; want.len()];
        dequantize_row(id, &blocks, &mut got).expect(&stem);
        for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
            let want = f32::from_le_bytes(*want);
            // The sign and payload of a computed NaN depend on the target.
            // Plain types only move bits.
            let computed_nan = name.starts_with('Q') && want.is_nan();
            assert!(
                got.to_bits() == want.to_bits() || computed_nan && got.is_nan(),
                "{stem} value {i}: got {got:e} ({:#010x}), want {want:e} ({:#010x})",
                got.to_bits(),
                want.to_bits()
            );
        }
        seen.insert(stem);
    }
    if other.is_some() {
        assert!(!seen.is_empty(), "no fixtures in {}", dir.display());
        return;
    }
    // A lost fixture must not pass.
    let real = [
        "Qwen3-0.6B-Q8_0.Q8_0",
        "SmolLM2-135M-Instruct-Q8_0.Q8_0",
        "qwen2.5-0.5b-instruct-q4_k_m.Q4_K",
        "qwen2.5-0.5b-instruct-q4_k_m.Q5_0",
        "qwen2.5-0.5b-instruct-q4_k_m.Q6_K",
        "qwen2.5-0.5b-instruct-q4_k_m.Q8_0",
    ];
    let expected = TYPES
        .iter()
        .map(|(name, _)| format!("synthetic.{name}"))
        .chain(real.map(str::to_owned));
    assert_eq!(seen, expected.collect());
}
