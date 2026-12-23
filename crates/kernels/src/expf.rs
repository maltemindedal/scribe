//! `exp` for `f32`, ported from ggml.
//!
//! The algorithm and constants are those of `ggml_v_expf` in
//! `ggml/src/ggml-cpu/vec.h` of llama.cpp, at the commit in
//! `tools/llama.cpp/PIN`, reduced from a vector to one lane. ggml adapted it
//! from Arm Limited's optimized routines.
//!
//! ggml is MIT licensed, Copyright (c) 2023-2026 The ggml authors. The
//! permission notice in this repository's `LICENSE` applies to that copyright
//! as well.

// The NEON and AVX2 versions use these constants too.

/// `1.5 * 2^23`. Adding it rounds a small value to the nearest integer, which
/// is then in the low mantissa bits of the sum.
pub(crate) const ROUND: f32 = 12_582_912.0;
/// ln 2 in two parts. The high one has few enough bits that its product with
/// an exponent is exact.
pub(crate) const LN2_HI: f32 = f32::from_bits(0x3f31_7200); // 0x1.62e4p-1
pub(crate) const LN2_LO: f32 = f32::from_bits(0x35bf_be8e); // 0x1.7f7d1cp-20
/// `exp(b) - 1` is close to `C1 b + C2 b^2 + C3 b^3 + C4 b^4 + C5 b^5`.
pub(crate) const C1: f32 = f32::from_bits(0x3f7f_fff6); // 0x1.ffffecp-1
pub(crate) const C2: f32 = f32::from_bits(0x3eff_fedb); // 0x1.fffdb6p-2
pub(crate) const C3: f32 = f32::from_bits(0x3e2a_af33); // 0x1.555e66p-3
pub(crate) const C4: f32 = f32::from_bits(0x3d2b_9f17); // 0x1.573e2ep-5
pub(crate) const C5: f32 = f32::from_bits(0x3c07_2010); // 0x1.0e4020p-7

/// `e^x`, within 2 ulp. Overflow gives infinity, underflow gives a subnormal
/// and then zero, and NaN stays NaN.
///
/// `mul_add` rounds once on every target, so the result has the same bits on
/// all of them and in ggml's NEON and AVX2 lanes.
#[inline]
pub fn expf(x: f32) -> f32 {
    // x = n ln2 + b, with n an integer and b in about [-ln2 / 2, ln2 / 2].
    let z = x.mul_add(std::f32::consts::LOG2_E, ROUND);
    let n = z - ROUND;
    let b = n.mul_add(-LN2_LO, n.mul_add(-LN2_HI, x));
    let u = b * b;
    let j = C5
        .mul_add(b, C4)
        .mul_add(u, C3.mul_add(b, C2))
        .mul_add(u, C1 * b);

    // `e` is n in the exponent field. Adding it to the bits of a power of two
    // multiplies that by 2^n.
    let e = z.to_bits() << 23;
    if n.abs() > 192.0 {
        // Out of range on either side, which includes both infinities.
        return if n > 0.0 { f32::INFINITY } else { 0.0 };
    }
    if n.abs() > 126.0 {
        // 2^n alone may not be a normal number, so scale in two steps.
        let d = if n > 0.0 { 0 } else { 0x8200_0000 };
        let s1 = f32::from_bits(0x7f00_0000u32.wrapping_add(d));
        let s2 = f32::from_bits(e.wrapping_sub(d));
        return s2.mul_add(j, s2) * s1;
    }
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    k.mul_add(j, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kernels;

    /// `|got - want|` in units of the `f32` spacing at `want`.
    fn ulps(got: f32, want: f64) -> f64 {
        // The biased `f64` exponent, not below that of 2^-126, where the
        // spacing stops shrinking. The spacing is 2^23 times smaller.
        let exponent = (want.to_bits() >> 52).max(1023 - 126);
        (f64::from(got) - want).abs() / f64::from_bits((exponent - 23) << 52)
    }

    #[test]
    fn expf_is_within_2_ulp_of_f64() {
        // The weekly Miri job runs this too, and is far slower.
        let step = if cfg!(miri) { 10_000_019 } else { 4_001 };
        // An even sample of the inputs whose result is finite and not zero.
        for end in [88.72283f32, -103.97] {
            let first = 0.0f32.copysign(end).to_bits();
            for bits in (first..=end.to_bits()).step_by(step) {
                let x = f32::from_bits(bits);
                let (got, want) = (expf(x), f64::from(x).exp());
                assert!(
                    ulps(got, want) <= 2.0,
                    "expf({x:e}) = {got:e}, not {want:e}"
                );
            }
        }
    }

    #[test]
    fn expf_has_the_bits_of_ggml() {
        // Printed by the NEON `ggml_v_expf` at the pinned commit. The AVX2 one
        // does the same operations. They cover each scaling path.
        for (x, bits) in [
            (0.0, 0x3f80_0000),
            (-1.0, 0x3ebc_5ab2),
            (0.5, 0x3fd3_094c),
            (-0.346_573_6, 0x3f35_04f2),
            (10.0, 0x46ac_14f0),
            (-20.25, 0x30dc_9ef0),
            (87.0, 0x7e36_d808),
            (88.5, 0x7f4c_dcc3),
            (88.72283, 0x7f7f_ff84),
            (-87.5, 0x006c_b2bb),
            (-100.0, 0x0000_001b),
            // Each of these changes when a constant of the polynomial or `LN2_LO`
            // is one unit off in its last place.
            (-0.06875109, 0x3f6e_fdba),
            (-0.06250301, 0x3f70_7d30),
            (0.06286572, 0x3f88_4e1c),
            (-0.06252483, 0x3f70_7bd9),
            (-0.066731356, 0x3f6f_796b),
            (0.18778703, 0x3f9a_7118),
            (0.11988405, 0x3f90_4d88),
            (0.23523119, 0x3fa1_f21d),
            (0.26244032, 0x3fa6_69a5),
            (24.951275, 0x517f_7b84),
            (72.78815, 0x7400_fd0e),
            // Each of these changes when one of the fused steps rounds twice.
            (10.050_634, 0x46b5_04f6),
            (24.949_944, 0x517f_2480),
            (0.257_511, 0x3fa5_982a),
            (-11.4, 0x373b_d444),
            (86.31, 0x7db7_6b78),
            (-86.62, 0x0103_07a3),
        ] {
            let got = expf(x).to_bits();
            assert_eq!(got, bits, "expf({x}) = {got:#010x}, not {bits:#010x}");
            // Every lane of a register, and an element after the last one.
            for kernels in [Kernels::scalar(), Kernels::detected()] {
                let mut all = [x; 9];
                kernels.exp(&mut all);
                assert_eq!(all.map(f32::to_bits), [bits; 9], "{kernels:?}, {x}");
            }
        }
    }

    #[test]
    fn expf_overflows_to_infinity_and_underflows_to_zero() {
        for x in [88.72284, 100.0, 1e10, f32::MAX, f32::INFINITY] {
            assert_eq!(expf(x), f32::INFINITY, "expf({x})");
        }
        for x in [-104.0, -150.0, -1e10, f32::MIN, f32::NEG_INFINITY] {
            assert_eq!(expf(x).to_bits(), 0, "expf({x})");
        }
        // The smallest result that is not zero.
        assert_eq!(expf(-103.97).to_bits(), 1);
    }

    #[test]
    fn expf_propagates_nan() {
        assert!(expf(f32::NAN).is_nan());
        assert!(expf(-f32::NAN).is_nan());
    }
}
