//! Conversions between the 16-bit float formats and `f32`, written by hand:
//! the primitive `f16` is unstable, and the `half` crate brings dependencies.
//!
//! The two f16 conversions treat NaN as F16C and NEON do: the sign and the top
//! payload bits stay, and the result is quiet. A SIMD kernel can then be
//! compared with these bit by bit.

/// Decodes an IEEE 754 half-precision value. Every finite value is exact.
pub fn f16_to_f32(bits: u16) -> f32 {
    let bits = u32::from(bits);
    let (exponent, mantissa) = (bits >> 10 & 31, bits & 1023);
    let magnitude = match exponent {
        // Subnormal: units of 2^-24.
        0 => (mantissa as f32 / (1u32 << 24) as f32).to_bits(),
        31 if mantissa == 0 => 0x7f80_0000,
        31 => 0x7fc0_0000 | mantissa << 13,
        // The exponent bias is 15 in f16 and 127 in f32.
        _ => (exponent + 112) << 23 | mantissa << 13,
    };
    f32::from_bits(bits >> 15 << 31 | magnitude)
}

/// Decodes a bfloat16 value, which is the top half of an `f32`. All bits stay,
/// so a signalling NaN stays signalling, as in ggml.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Encodes `value` as an f16, rounding to nearest with ties to even. From
/// 65520 up the result is infinity.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    let half = match magnitude {
        // NaN.
        0x7f80_0001.. => 0x7e00 | magnitude >> 13 & 0x3ff,
        // 65536 and up.
        0x4780_0000.. => 0x7c00,
        // 2^-14 and up are normal. A carry out of the mantissa raises the
        // exponent, which also turns 65520 into infinity.
        0x3880_0000.. => shift_to_even(magnitude - (112 << 23), 13),
        // 2^-25 and up: units of 2^-24.
        0x3300_0000.. => {
            let mantissa = magnitude & 0x7f_ffff | 0x80_0000;
            shift_to_even(mantissa, 126 - (magnitude >> 23))
        }
        _ => 0,
    };
    (bits >> 16 & 0x8000 | half) as u16
}

/// `v / 2^shift`, rounded to nearest with ties to even.
fn shift_to_even(v: u32, shift: u32) -> u32 {
    let odd = v >> shift & 1;
    (v + (1 << (shift - 1)) - 1 + odd) >> shift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_matches_its_definition_for_every_pattern() {
        for bits in 0..=u16::MAX {
            let got = f16_to_f32(bits);
            let (exponent, mantissa) = (bits >> 10 & 31, bits & 1023);
            assert_eq!(got.is_sign_negative(), bits >> 15 == 1, "{bits:#06x}");
            let units = f64::from(mantissa);
            let magnitude = match exponent {
                0 => units / f64::from(1u32 << 24),
                31 if mantissa == 0 => f64::INFINITY,
                31 => {
                    // Quiet, with the payload in the top mantissa bits.
                    let payload = u32::from(mantissa | 0x200) << 13;
                    assert_eq!(
                        got.to_bits() << 1 >> 1,
                        0x7f80_0000 | payload,
                        "{bits:#06x}"
                    );
                    continue;
                }
                _ => (1024.0 + units) * f64::from(1u32 << exponent) / f64::from(1u32 << 25),
            };
            assert_eq!(f64::from(got.abs()), magnitude, "{bits:#06x}");
        }
    }

    #[test]
    fn f16_survives_a_round_trip() {
        for bits in 0..=u16::MAX {
            let nan = bits & 0x7fff > 0x7c00;
            let want = if nan { bits | 0x200 } else { bits };
            assert_eq!(f32_to_f16(f16_to_f32(bits)), want, "{bits:#06x}");
        }
    }

    #[test]
    fn f32_to_f16_rounds_to_nearest_even() {
        // Exact, unlike `powi`: 2^-23, 2^-11 and 2^-24.
        let ulp = f32::EPSILON;
        let half = 1.0 / 2048.0;
        let tiny = 1.0 / (1u32 << 24) as f32;
        for (value, want) in [
            // Ties go to the even neighbour, down and up.
            (1.0 + half, 0x3c00),
            (1.0 + half + ulp, 0x3c01),
            (1.0 + 3.0 * half, 0x3c02),
            (1.0 + 3.0 * half - ulp, 0x3c01),
            // The carry reaches the exponent.
            (2.0 - ulp, 0x4000),
            // Subnormal results, in units of 2^-24.
            (tiny, 0x0001),
            (0.5 * tiny, 0x0000),
            ((0.5 * tiny).next_up(), 0x0001),
            (1.5 * tiny, 0x0002),
            (2.5 * tiny, 0x0002),
            (1023.0 * tiny, 0x03ff),
            // Halfway to the smallest normal value.
            (1023.5 * tiny, 0x0400),
            ((1023.5 * tiny).next_down(), 0x03ff),
            // Everything below that is zero, also the f32 subnormals.
            (f32::MIN_POSITIVE, 0),
            (f32::from_bits(1), 0),
            (0.0, 0),
            // The largest f16 is 65504. Halfway to 65536 is infinity.
            (65504.0, 0x7bff),
            (65520f32.next_down(), 0x7bff),
            (65520.0, 0x7c00),
            (65536.0, 0x7c00),
            (f32::MAX, 0x7c00),
            (f32::INFINITY, 0x7c00),
        ] {
            assert_eq!(f32_to_f16(value), want, "{value:e}");
            assert_eq!(f32_to_f16(-value), want | 0x8000, "-{value:e}");
        }
    }

    #[test]
    fn f32_to_f16_keeps_nan() {
        for (bits, want) in [
            (0x7fc0_0000, 0x7e00),
            // Signalling, with a payload that does not fit.
            (0x7f80_0001, 0x7e00),
            (0xff80_2000, 0xfe01),
            (0xffff_ffff, 0xffff),
        ] {
            assert_eq!(f32_to_f16(f32::from_bits(bits)), want, "{bits:#010x}");
        }
    }

    #[test]
    fn bf16_is_the_top_half_of_an_f32() {
        for bits in 0..=u16::MAX {
            assert_eq!(bf16_to_f32(bits).to_bits(), u32::from(bits) << 16);
        }
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc020), -2.5);
    }
}
