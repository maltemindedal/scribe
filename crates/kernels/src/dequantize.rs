//! Scalar dequantisers. They are the reference for the SIMD kernels, so each
//! one states where the bits of value `i` are and leaves speed aside.
//!
//! The layouts are those of `ggml-common.h`. With an f16 scale, every product
//! of scale, sub-scale and value fits in the 24 bits of an `f32` mantissa and is
//! exact. Only adding or subtracting the minimum rounds, so a fused
//! multiply-add gives the same bits.

use crate::scalar::{bf16_to_f32, f16_to_f32};
use crate::{
    Block, BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K,
    BlockQ6K, BlockQ8_0, BlockQ8K, cast_blocks,
};

/// The type id or the lengths given to [`dequantize_row`] do not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DequantizeError {
    /// No dequantiser exists for this ggml type id.
    UnsupportedType(u32),
    /// The input and the output are not the same number of whole blocks.
    LengthMismatch {
        /// Length of the input.
        bytes: usize,
        /// Length of the output.
        values: usize,
        /// Bytes in one block of this type.
        block_bytes: usize,
        /// Values in one block of this type.
        block_values: usize,
    },
}

impl std::fmt::Display for DequantizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedType(id) => write!(f, "cannot dequantise ggml type {id}"),
            Self::LengthMismatch {
                bytes,
                values,
                block_bytes,
                block_values,
            } => write!(
                f,
                "{bytes} bytes and {values} values are not the same number of blocks \
                 of {block_bytes} bytes and {block_values} values"
            ),
        }
    }
}

impl std::error::Error for DequantizeError {}

/// Decodes the blocks in `src` to `out`. `type_id` is a ggml type id, as in
/// [`Block::ID`]: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K,
/// or Q8_K.
///
/// The id and the bytes can come from a hostile file, so an id without a
/// dequantiser and lengths that do not fit are errors, not panics. `out` is
/// then unchanged. Every bit pattern of a block is valid: an infinite or NaN
/// scale gives infinite or NaN values.
///
/// Q8_K has no independent reference. gguf-py cannot read it, so only its
/// definition checks it.
pub fn dequantize_row(type_id: u32, src: &[u8], out: &mut [f32]) -> Result<(), DequantizeError> {
    match type_id {
        0 => plain(src, out, f32::from_le_bytes),
        1 => plain(src, out, f16_le),
        30 => plain(src, out, |b| bf16_to_f32(u16::from_le_bytes(b))),
        BlockQ4_0::ID => blocks(src, out, q4_0),
        BlockQ4_1::ID => blocks(src, out, q4_1),
        BlockQ5_0::ID => blocks(src, out, q5_0),
        BlockQ5_1::ID => blocks(src, out, q5_1),
        BlockQ8_0::ID => blocks(src, out, q8_0),
        BlockQ2K::ID => blocks(src, out, q2_k),
        BlockQ3K::ID => blocks(src, out, q3_k),
        BlockQ4K::ID => blocks(src, out, q4_k),
        BlockQ5K::ID => blocks(src, out, q5_k),
        BlockQ6K::ID => blocks(src, out, q6_k),
        BlockQ8K::ID => blocks(src, out, q8_k),
        _ => Err(DequantizeError::UnsupportedType(type_id)),
    }
}

/// Decodes one value from each `N` bytes.
fn plain<const N: usize>(
    src: &[u8],
    out: &mut [f32],
    decode: impl Fn([u8; N]) -> f32,
) -> Result<(), DequantizeError> {
    let (values, rest) = src.as_chunks::<N>();
    if !rest.is_empty() || values.len() != out.len() {
        return Err(DequantizeError::LengthMismatch {
            bytes: src.len(),
            values: out.len(),
            block_bytes: N,
            block_values: 1,
        });
    }
    for (out, &value) in out.iter_mut().zip(values) {
        *out = decode(value);
    }
    Ok(())
}

/// Decodes `N` values from each block.
fn blocks<B: Block, const N: usize>(
    src: &[u8],
    out: &mut [f32],
    decode: impl Fn(&B, &mut [f32; N]),
) -> Result<(), DequantizeError> {
    let mismatch = DequantizeError::LengthMismatch {
        bytes: src.len(),
        values: out.len(),
        block_bytes: B::BYTES,
        block_values: N,
    };
    let blocks = cast_blocks::<B>(src).map_err(|_| mismatch)?;
    let (out, rest) = out.as_chunks_mut::<N>();
    if !rest.is_empty() || blocks.len() != out.len() {
        return Err(mismatch);
    }
    for (block, out) in blocks.iter().zip(out) {
        decode(block, out);
    }
    Ok(())
}

fn f16_le(bytes: [u8; 2]) -> f32 {
    f16_to_f32(u16::from_le_bytes(bytes))
}

fn fill<const N: usize>(out: &mut [f32; N], value: impl Fn(usize) -> f32) {
    for (i, out) in out.iter_mut().enumerate() {
        *out = value(i);
    }
}

/// Field `i` of an array of `BITS`-bit fields. A run of `RUN` bytes holds its
/// first `RUN` fields in the low bits, the next `RUN` in the bits above, and so
/// on. Every ggml layout is a case of this.
fn field<const BITS: usize, const RUN: usize>(bytes: &[u8], i: usize) -> u8 {
    let per_byte = 8 / BITS;
    let byte = bytes[i / (RUN * per_byte) * RUN + i % RUN];
    byte >> (i / RUN % per_byte * BITS) & ((1 << BITS) - 1)
}

fn q4_0(b: &BlockQ4_0, out: &mut [f32; 32]) {
    let d = f16_le(b.d);
    fill(out, |i| (f32::from(field::<4, 16>(&b.qs, i)) - 8.0) * d);
}

fn q4_1(b: &BlockQ4_1, out: &mut [f32; 32]) {
    let (d, m) = (f16_le(b.d), f16_le(b.m));
    fill(out, |i| f32::from(field::<4, 16>(&b.qs, i)) * d + m);
}

/// Value `i` of Q5_0 and Q5_1. The fifth bits are one little-endian `u32`.
fn five_bits(qs: &[u8; 16], qh: &[u8; 4], i: usize) -> f32 {
    f32::from(field::<4, 16>(qs, i) | field::<1, 1>(qh, i) << 4)
}

fn q5_0(b: &BlockQ5_0, out: &mut [f32; 32]) {
    let d = f16_le(b.d);
    fill(out, |i| (five_bits(&b.qs, &b.qh, i) - 16.0) * d);
}

fn q5_1(b: &BlockQ5_1, out: &mut [f32; 32]) {
    let (d, m) = (f16_le(b.d), f16_le(b.m));
    fill(out, |i| five_bits(&b.qs, &b.qh, i) * d + m);
}

pub(crate) fn q8_0(b: &BlockQ8_0, out: &mut [f32; 32]) {
    let d = f16_le(b.d);
    fill(out, |i| f32::from(b.qs[i]) * d);
}

fn q2_k(b: &BlockQ2K, out: &mut [f32; 256]) {
    let (d, dmin) = (f16_le(b.d), f16_le(b.dmin));
    fill(out, |i| {
        let scales = b.scales[i / 16];
        let (scale, min) = (d * f32::from(scales & 15), dmin * f32::from(scales >> 4));
        scale * f32::from(field::<2, 32>(&b.qs, i)) - min
    });
}

fn q3_k(b: &BlockQ3K, out: &mut [f32; 256]) {
    let d = f16_le(b.d);
    // 16 six-bit scales: all the low four bits, then all the high two bits.
    let (low, high) = b.scales.split_at(8);
    let scales: [f32; 16] = std::array::from_fn(|j| {
        let scale = field::<4, 8>(low, j) | field::<2, 4>(high, j) << 4;
        d * (f32::from(scale) - 32.0)
    });
    fill(out, |i| {
        let q = field::<2, 32>(&b.qs, i) | field::<1, 32>(&b.hmask, i) << 2;
        scales[i / 16] * (f32::from(q) - 4.0)
    });
}

/// The eight scales and eight minimums of Q4_K and Q5_K, six bits each. The
/// last four of each are split: four bits in the last bytes, and two at the
/// top of the first bytes.
fn scales_and_mins(d: [u8; 2], dmin: [u8; 2], packed: &[u8; 12]) -> [(f32, f32); 8] {
    let (d, dmin) = (f16_le(d), f16_le(dmin));
    std::array::from_fn(|j| {
        let (scale, min) = if j < 4 {
            (packed[j] & 63, packed[j + 4] & 63)
        } else {
            let low = packed[j + 4];
            (
                low & 15 | packed[j - 4] >> 6 << 4,
                low >> 4 | packed[j] >> 6 << 4,
            )
        };
        (d * f32::from(scale), dmin * f32::from(min))
    })
}

fn q4_k(b: &BlockQ4K, out: &mut [f32; 256]) {
    let scales = scales_and_mins(b.d, b.dmin, &b.scales);
    fill(out, |i| {
        let (scale, min) = scales[i / 32];
        scale * f32::from(field::<4, 32>(&b.qs, i)) - min
    });
}

fn q5_k(b: &BlockQ5K, out: &mut [f32; 256]) {
    let scales = scales_and_mins(b.d, b.dmin, &b.scales);
    fill(out, |i| {
        let (scale, min) = scales[i / 32];
        let q = field::<4, 32>(&b.qs, i) | field::<1, 32>(&b.qh, i) << 4;
        scale * f32::from(q) - min
    });
}

fn q6_k(b: &BlockQ6K, out: &mut [f32; 256]) {
    let d = f16_le(b.d);
    fill(out, |i| {
        let q = field::<4, 64>(&b.ql, i) | field::<2, 32>(&b.qh, i) << 4;
        d * f32::from(b.scales[i / 16]) * (f32::from(q) - 32.0)
    });
}

fn q8_k(b: &BlockQ8K, out: &mut [f32; 256]) {
    let d = f32::from_le_bytes(b.d);
    fill(out, |i| d * f32::from(b.qs[i]));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Block, BlockQ8K};

    /// Id, bytes per block and values per block, from `ggml.c`'s type table.
    const TYPES: [(u32, usize, usize); 14] = [
        (0, 4, 1),
        (1, 2, 1),
        (2, 18, 32),
        (3, 20, 32),
        (6, 22, 32),
        (7, 24, 32),
        (8, 34, 32),
        (10, 84, 256),
        (11, 110, 256),
        (12, 144, 256),
        (13, 176, 256),
        (14, 210, 256),
        (15, 292, 256),
        (30, 2, 1),
    ];

    #[test]
    #[expect(clippy::disallowed_methods, reason = "the test sets the size")]
    fn lengths_that_do_not_fit_are_errors_and_leave_the_output() {
        for (id, block_bytes, block_values) in TYPES {
            let (bytes, values) = (2 * block_bytes, 2 * block_values);
            for (bytes, values) in [
                (bytes - 1, values),
                (bytes + 1, values),
                (bytes, values - 1),
                (bytes, values + 1),
                // Whole blocks, but not the same number.
                (bytes, values / 2),
                (bytes / 2, values),
                (0, values),
                (bytes, 0),
            ] {
                let mut out = vec![7.0; values];
                assert_eq!(
                    dequantize_row(id, &vec![1; bytes], &mut out),
                    Err(DequantizeError::LengthMismatch {
                        bytes,
                        values,
                        block_bytes,
                        block_values
                    }),
                );
                assert!(out.iter().all(|&v| v == 7.0), "type {id}");
            }
            let mut out = vec![7.0; values];
            assert_eq!(dequantize_row(id, &vec![0; bytes], &mut out), Ok(()));
            assert!(out.iter().all(|&v| v == 0.0), "type {id}");
            assert_eq!(dequantize_row(id, &[], &mut []), Ok(()));
        }
    }

    #[test]
    fn every_other_type_id_is_an_error() {
        for id in (0..1000).chain([u32::MAX]) {
            if TYPES.iter().any(|t| t.0 == id) {
                continue;
            }
            let mut out = [7.0; 256];
            assert_eq!(
                dequantize_row(id, &[0; 256], &mut out),
                Err(DequantizeError::UnsupportedType(id))
            );
            assert_eq!(out, [7.0; 256]);
        }
    }

    #[test]
    fn errors_name_the_numbers() {
        let mut out = [0.0; 31];
        let error = dequantize_row(8, &[0; 34], &mut out).unwrap_err();
        assert_eq!(
            error.to_string(),
            "34 bytes and 31 values are not the same number of blocks of 34 bytes and 32 values"
        );
        let error = dequantize_row(9, &[], &mut []).unwrap_err();
        assert_eq!(error.to_string(), "cannot dequantise ggml type 9");
    }

    /// gguf-py has no Q8_K, so this follows the definition only.
    #[test]
    fn q8_k_is_the_scale_times_each_value() {
        let mut bytes = Vec::new();
        for scale in [0.75f32, -3.0] {
            bytes.extend(scale.to_le_bytes());
            bytes.extend((0..=255u8).map(|i| i.wrapping_sub(128)));
            // The sums are not read.
            bytes.extend([0xff; 32]);
        }
        let mut out = [0.0; 512];
        dequantize_row(BlockQ8K::ID, &bytes, &mut out).unwrap();
        for (i, got) in out.into_iter().enumerate() {
            let scale = if i < 256 { 0.75 } else { -3.0 };
            assert_eq!(got, scale * ((i % 256) as f32 - 128.0), "value {i}");
        }
    }
}
