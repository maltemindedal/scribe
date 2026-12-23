//! The kernels that this CPU gets, against the scalar ones, bit for bit.
//!
//! `docs/numerics.md` says why the bound is 0 ulp. Only the sign and payload
//! of a NaN may differ.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use kernels::Kernels;
use kernels::scalar::{RopePairing, f32_to_f16};

/// The name of this test is how the verifier shows which kernels a run
/// compared. On a CPU without them it fails, because every other test here
/// would compare the scalar kernels with themselves.
#[cfg(target_arch = "aarch64")]
#[test]
fn neon_kernels_are_active() {
    assert_eq!(Kernels::detected().isa(), kernels::Isa::Neon);
}

/// As on arm64.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernels_are_active() {
    assert_eq!(Kernels::detected().isa(), kernels::Isa::Avx2);
}

/// Works in place on `out`, and reads `x` and `y` of the same length.
type Op = fn(&Kernels, out: &mut [f32], x: &[f32], y: &[f32]);

const OPS: [(&str, Op); 11] = [
    ("exp", |k, out, _, _| k.exp(out)),
    ("softmax", |k, out, _, _| k.softmax(out)),
    ("silu", |k, out, _, _| k.silu(out)),
    ("swiglu", |k, out, x, y| k.swiglu(x, y, out)),
    ("axpy", |k, out, x, _| k.axpy(-1.7, x, out)),
    ("rms_norm", |k, out, x, y| {
        if !x.is_empty() {
            k.rms_norm(x, y, 1e-6, out);
        }
    }),
    ("rope normal", |k, out, x, y| {
        let n = out.len() / 2;
        k.rope(&mut out[..2 * n], &x[..n], &y[..n], RopePairing::Normal);
    }),
    ("rope neox", |k, out, x, y| {
        let n = out.len() / 2;
        k.rope(&mut out[..2 * n], &x[..n], &y[..n], RopePairing::Neox);
    }),
    ("dot", |k, out, x, y| {
        let sum = k.dot(x, y);
        out.iter_mut().for_each(|out| *out = sum);
    }),
    ("dot_f16", |k, out, x, y| {
        // One element in front, so that the slice is not aligned either.
        let y = [0.0].iter().chain(y).map(|&y| f32_to_f16(y));
        let sum = k.dot_f16(x, &y.collect::<Vec<u16>>()[1..]);
        out.iter_mut().for_each(|out| *out = sum);
    }),
    ("matvec", |k, out, x, y| {
        // Three rows. The results go to the first elements that exist.
        if !x.is_empty() {
            let w = [y, x, y].concat();
            let mut rows = [0.0; 3];
            k.matvec(&w, x, &mut rows);
            out.iter_mut().zip(rows).for_each(|(out, row)| *out = row);
        }
    }),
];

/// Every remainder of a register and of 16 lanes, and sizes of the models.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=70).chain(127..=129).chain([1000, 1024, 3072])
}

/// A small generator, so that a failure can be repeated.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    /// Magnitudes from about 2^-10 to 2^6, so that sums in another order have
    /// other bits, and `exp` meets each of its cases.
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let unit = (self.next() >> 7) as f32 / (1u32 << 23) as f32 - 1.0;
                unit * f32::powi(2.0, (self.next() % 17) as i32 - 10)
            })
            .collect()
    }
}

/// Values that a vector instruction can treat in another way.
const SPECIAL: [f32; 14] = [
    f32::NAN,
    -f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    f32::MIN_POSITIVE,
    -1e-42,
    f32::MAX,
    f32::MIN,
    // Near the ends of the range of `exp`.
    88.7,
    -88.0,
    -103.5,
    200.0,
];

/// Runs `op` on a copy of `out` that starts `offset` elements into a buffer,
/// and checks that nothing around it is written.
#[track_caller]
fn run(op: Op, k: &Kernels, offset: usize, out: &[f32], x: &[f32], y: &[f32]) -> Vec<f32> {
    const AROUND: [f32; 20] = [7.0; 20];
    let shifted = |v: &[f32]| [&AROUND[..offset], v, &AROUND].concat();
    let inside = offset..offset + out.len();
    let (mut buffer, x, y) = (shifted(out), shifted(x), shifted(y));
    op(
        k,
        &mut buffer[inside.clone()],
        &x[inside.clone()],
        &y[inside.clone()],
    );
    let after = buffer.split_off(inside.end);
    let result = buffer.split_off(offset);
    assert!(buffer.iter().chain(&after).all(|&v| v == 7.0));
    result
}

/// Compares `op` on both kernels, starting at `offset`.
#[track_caller]
fn compare((name, op): (&str, Op), offset: usize, out: &[f32], x: &[f32], y: &[f32]) {
    let got = run(op, Kernels::detected(), offset, out, x, y);
    let want = run(op, Kernels::scalar(), offset, out, x, y);
    let n = out.len();
    for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
        let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
        assert!(same, "{name}, element {i} of {n}: {got:e}, scalar {want:e}");
    }
}

#[test]
fn every_length_and_alignment_has_the_scalar_bits() {
    let mut random = Random(29);
    for op in OPS {
        for n in lengths() {
            for offset in 0..4 {
                let [out, x, y] = [(); 3].map(|()| random.values(n));
                compare(op, offset, &out, &x, &y);
            }
        }
    }
}

/// The squares are added in `f64` and the sum is rounded to `f32`, which hides
/// the order of the additions for nearly every input. Here two of the squares
/// decide the rounding, and in some of the rotations another order loses them.
#[test]
fn rms_norm_adds_the_squares_in_the_scalar_order() {
    let rms_norm = OPS.into_iter().find(|op| op.0 == "rms_norm").unwrap();
    let small = f32::from_bits(0x3234_d69c);
    let mut x = [0.0; 16];
    x[..4].copy_from_slice(&[1.0 / 4096.0, small, small, f32::from_bits(0x3f91_32d9)]);
    for _ in 0..16 {
        compare(rms_norm, 0, &x, &x, &[1.0; 16]);
        x.rotate_right(1);
    }
}

/// 37 elements are full chunks of 16 lanes, then a full register, then some
/// left over, with either register width.
#[test]
fn a_special_value_anywhere_has_the_scalar_result() {
    const N: usize = 37;
    let mut random = Random(30);
    for op in OPS {
        for special in SPECIAL {
            for at in 0..N {
                for operand in 0..3 {
                    let mut values = [(); 3].map(|()| random.values(N));
                    values[operand][at] = special;
                    let [out, x, y] = values;
                    compare(op, 0, &out, &x, &y);
                }
            }
        }
    }
}

/// Rows where the kernels leave the usual path.
#[test]
fn masked_and_uniform_rows_have_the_scalar_result() {
    for op in OPS {
        for n in lengths() {
            for special in SPECIAL {
                let row: Vec<f32> = (0..n).map(|_| special).collect();
                compare(op, 0, &row, &row, &row);
                // The last element is the only one that is not masked.
                let mut row: Vec<f32> = (0..n).map(|_| f32::NEG_INFINITY).collect();
                if let Some(last) = row.last_mut() {
                    *last = special;
                }
                compare(op, 0, &row, &row, &row);
            }
        }
    }
}

#[test]
fn softmax_of_a_masked_row_is_zero_and_nan_is_not_hidden() {
    let k = Kernels::detected();
    for n in lengths() {
        let mut row: Vec<f32> = (0..n).map(|_| f32::NEG_INFINITY).collect();
        k.softmax(&mut row);
        assert!(row.iter().all(|&v| v == 0.0), "{row:?}");
        for at in 0..n {
            let mut row: Vec<f32> = (0..n).map(|_| f32::NEG_INFINITY).collect();
            row[at] = f32::NAN;
            k.softmax(&mut row);
            assert!(row.iter().all(|v| v.is_nan()), "NaN at {at}: {row:?}");
        }
    }
}

/// A sample of every bit pattern of `f32`, 257 values at a time, so that each
/// call has full registers and an element left over.
#[test]
fn exp_and_silu_have_the_scalar_bits_over_the_whole_range() {
    let bits: Vec<u32> = (0..=u32::MAX).step_by(4_001).collect();
    for bits in bits.chunks(257) {
        let x: Vec<f32> = bits.iter().map(|&bits| f32::from_bits(bits)).collect();
        for op in &OPS[..3] {
            if op.0 != "softmax" {
                compare(*op, 0, &x, &x, &x);
            }
        }
    }
}

/// The product of a value and 1 is the value, so this is the conversion.
#[test]
fn every_f16_is_converted_as_in_the_scalar_code() {
    for half in 0..=u16::MAX {
        let (mut one, mut b) = ([0.0; 16], [0; 16]);
        one[usize::from(half) % 16] = 1.0;
        b[usize::from(half) % 16] = half;
        let got = Kernels::detected().dot_f16(&one, &b);
        let want = Kernels::scalar().dot_f16(&one, &b);
        let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
        assert!(same, "{half:#06x}: {got:e}, scalar {want:e}");
    }
}

#[test]
fn shapes_that_do_not_fit_are_rejected() {
    #[track_caller]
    fn rejects(message: &str, op: impl FnOnce() + std::panic::UnwindSafe) {
        let panic = std::panic::catch_unwind(op).expect_err(message);
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or(panic.downcast_ref::<&str>().copied())
            .unwrap();
        assert!(text.contains(message), "{text}");
    }
    for k in [Kernels::scalar(), Kernels::detected()] {
        // Long enough that a kernel that trusts the first length reads outside.
        rejects("dot: lengths", || _ = k.dot(&[0.0; 32], &[0.0; 16]));
        rejects("dot_f16: lengths", || _ = k.dot_f16(&[0.0; 32], &[0; 16]));
        rejects("axpy: lengths", || k.axpy(1.0, &[0.0; 16], &mut [0.0; 32]));
        rejects("swiglu: up", || {
            k.swiglu(&[0.0; 32], &[0.0; 16], &mut [0.0; 32]);
        });
        rejects("swiglu: output", || {
            k.swiglu(&[0.0; 32], &[0.0; 32], &mut [0.0; 16]);
        });
        rejects("rms_norm: empty", || k.rms_norm(&[], &[], 0.1, &mut []));
        rejects("rms_norm: weight", || {
            k.rms_norm(&[0.0; 32], &[0.0; 16], 0.1, &mut [0.0; 32]);
        });
        rejects("rms_norm: output", || {
            k.rms_norm(&[0.0; 32], &[0.0; 32], 0.1, &mut [0.0; 16]);
        });
        for (head, cos, sin) in [(31, 16, 16), (32, 8, 16), (32, 16, 8), (64, 16, 16)] {
            for pairing in [RopePairing::Normal, RopePairing::Neox] {
                rejects("rope: a head", || {
                    k.rope(
                        &mut [0.0; 64][..head],
                        &[0.0; 16][..cos],
                        &[0.0; 16][..sin],
                        pairing,
                    );
                });
            }
        }
        rejects("matvec: empty", || k.matvec(&[], &[], &mut [0.0]));
        rejects("matvec: the weight", || {
            k.matvec(&[0.0; 32], &[0.0; 16], &mut [0.0; 3]);
        });
    }
}
