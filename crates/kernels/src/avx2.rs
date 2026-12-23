//! The vector operations of [`Kernels`] in AVX2, FMA and F16C, with the bits
//! of the scalar ones.
//!
//! Every function here has the same `#[target_feature]`. The compiler inlines a
//! function only where its features are on, so a caller that lacks one of them,
//! such as a loop over rows, would pay a call per register. `tests/codegen.rs`
//! checks both the attributes and the calls.
//!
//! Only the loads and stores are `unsafe`. Each takes an array, so it cannot
//! go past the end of a slice.

use core::arch::x86_64::*;

use crate::dispatch::{Isa, Kernels};
use crate::expf::{C1, C2, C3, C4, C5, LN2_HI, LN2_LO, ROUND};
use crate::scalar::{self, LANES, RopePairing};

/// Only for a CPU that has the features below.
pub(crate) static KERNELS: Kernels = Kernels {
    isa: Isa::Avx2,
    exp,
    softmax,
    silu,
    swiglu,
    rms_norm,
    rope,
    axpy,
    dot,
    dot_f16,
    matvec,
};

/// `f32` values in a register.
const WIDTH: usize = 8;
/// Registers that hold the 16 running values of a reduction.
const REGISTERS: usize = LANES / WIDTH;

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load(x: &[f32; WIDTH]) -> __m256 {
    // SAFETY: `x` is the 32 bytes that are read. Any alignment will do.
    unsafe { _mm256_loadu_ps(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store(out: &mut [f32; WIDTH], v: __m256) {
    // SAFETY: `out` is the 32 bytes that are written. Any alignment will do.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_half(x: &[f32; WIDTH / 2]) -> __m128 {
    // SAFETY: `x` is the 16 bytes that are read. Any alignment will do.
    unsafe { _mm_loadu_ps(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_f16(x: &[u16; WIDTH]) -> __m256 {
    // SAFETY: `x` is the 16 bytes that are read. Any alignment will do.
    let bits = unsafe { _mm_loadu_si128(x.as_ptr().cast()) };
    _mm256_cvtph_ps(bits)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store_f64(out: &mut [f64; WIDTH / 2], v: __m256d) {
    // SAFETY: `out` is the 32 bytes that are written. Any alignment will do.
    unsafe { _mm256_storeu_pd(out.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store_lanes(v: [__m256; REGISTERS]) -> [f32; LANES] {
    let mut lanes = [0.0; LANES];
    for (lanes, v) in lanes.as_chunks_mut().0.iter_mut().zip(v) {
        store(lanes, v);
    }
    lanes
}

/// [`scalar::expf`] in each lane. The comments are there.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn expf(x: __m256) -> __m256 {
    let round = _mm256_set1_ps(ROUND);
    let z = _mm256_fmadd_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E), round);
    let n = _mm256_sub_ps(z, round);
    let b = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), x);
    let b = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), b);
    let u = _mm256_mul_ps(b, b);
    let high = _mm256_fmadd_ps(_mm256_set1_ps(C5), b, _mm256_set1_ps(C4));
    let low = _mm256_fmadd_ps(_mm256_set1_ps(C3), b, _mm256_set1_ps(C2));
    let first = _mm256_mul_ps(_mm256_set1_ps(C1), b);
    let j = _mm256_fmadd_ps(_mm256_fmadd_ps(high, u, low), u, first);

    let e = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
    let one = _mm256_castps_si256(_mm256_set1_ps(1.0));
    let k = _mm256_castsi256_ps(_mm256_add_epi32(e, one));
    let near = _mm256_fmadd_ps(k, j, k);
    // Compares magnitudes. False for NaN, which `near` keeps.
    let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), n);
    let far = _mm256_cmp_ps::<_CMP_GT_OQ>(magnitude, _mm256_set1_ps(126.0));
    if _mm256_movemask_ps(far) == 0 {
        return near;
    }
    let positive = _mm256_cmp_ps::<_CMP_GT_OQ>(n, _mm256_setzero_ps());
    let d = _mm256_andnot_si256(
        _mm256_castps_si256(positive),
        _mm256_set1_epi32(0x8200_0000_u32 as i32),
    );
    let s1 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_set1_epi32(0x7f00_0000), d));
    let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, d));
    let in_two_steps = _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1);
    // `s1` is 2^127 or 2^-125, so its square is infinity or 0.
    let out = _mm256_cmp_ps::<_CMP_GT_OQ>(magnitude, _mm256_set1_ps(192.0));
    let far_value = _mm256_blendv_ps(in_two_steps, _mm256_mul_ps(s1, s1), out);
    _mm256_blendv_ps(near, far_value, far)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn exp(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, expf(load(x)));
    }
    for x in tail {
        *x = scalar::expf(*x);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn softmax(x: &mut [f32]) {
    let max = largest(x);
    if scalar::is_masked(x, max) {
        x.fill(0.0);
        return;
    }
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, expf(_mm256_sub_ps(load(x), _mm256_set1_ps(max))));
    }
    for x in tail {
        *x = scalar::expf(*x - max);
    }
    let sum = sum(x);
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, _mm256_div_ps(load(x), _mm256_set1_ps(sum)));
    }
    for x in tail {
        *x /= sum;
    }
}

/// The largest element, or another one or `-inf` if there is a NaN. Then every
/// result of the softmax is NaN, whatever this returns.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn largest(x: &[f32]) -> f32 {
    let mut lanes = [_mm256_set1_ps(f32::NEG_INFINITY); REGISTERS];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (lane, x) in lanes.iter_mut().zip(x.as_chunks().0) {
            *lane = _mm256_max_ps(*lane, load(x));
        }
    }
    let start = f32::NEG_INFINITY;
    let larger = scalar::larger;
    scalar::finish(store_lanes(lanes), tail, start, larger, larger)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum(x: &[f32]) -> f32 {
    let mut lanes = [_mm256_setzero_ps(); REGISTERS];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (lane, x) in lanes.iter_mut().zip(x.as_chunks().0) {
            *lane = _mm256_add_ps(*lane, load(x));
        }
    }
    let add = |a, b| a + b;
    scalar::finish(store_lanes(lanes), tail, 0.0, add, add)
}

/// `x / (1 + e^-x)`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn silu_lanes(x: __m256) -> __m256 {
    let minus_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), expf(minus_x)))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn silu(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, silu_lanes(load(x)));
    }
    for x in tail {
        *x = scalar::silu(*x);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let (gates, gate_tail) = gate.as_chunks();
    let (ups, up_tail) = up.as_chunks();
    let (outs, out_tail) = out.as_chunks_mut();
    for ((out, gate), up) in outs.iter_mut().zip(gates).zip(ups) {
        store(out, _mm256_mul_ps(silu_lanes(load(gate)), load(up)));
    }
    scalar::swiglu(gate_tail, up_tail, out_tail);
}

#[target_feature(enable = "avx2,fma,f16c")]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let scale = scalar::rms_scale(sum_of_squares(x), x.len(), eps);
    let (xs, x_tail) = x.as_chunks();
    let (weights, weight_tail) = weight.as_chunks();
    let (outs, out_tail) = out.as_chunks_mut();
    for ((out, x), weight) in outs.iter_mut().zip(xs).zip(weights) {
        let scaled = _mm256_mul_ps(load(x), _mm256_set1_ps(scale));
        store(out, _mm256_mul_ps(scaled, load(weight)));
    }
    for ((out, x), weight) in out_tail.iter_mut().zip(x_tail).zip(weight_tail) {
        *out = x * scale * weight;
    }
}

/// The squares are `f32` and the running values `f64`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum_of_squares(x: &[f32]) -> f64 {
    let mut halves = [_mm256_setzero_pd(); 2 * REGISTERS];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (half, x) in halves
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(x.as_chunks().0)
        {
            let x = load(x);
            let square = _mm256_mul_ps(x, x);
            let low = _mm256_castps256_ps128(square);
            let high = _mm256_extractf128_ps::<1>(square);
            half[0] = _mm256_add_pd(half[0], _mm256_cvtps_pd(low));
            half[1] = _mm256_add_pd(half[1], _mm256_cvtps_pd(high));
        }
    }
    let mut lanes = [0.0; LANES];
    for (lanes, half) in lanes.as_chunks_mut().0.iter_mut().zip(halves) {
        store_f64(lanes, half);
    }
    scalar::finish(lanes, tail, 0.0, scalar::add_square, |a, b| a + b)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn rope(head: &mut [f32], cos: &[f32], sin: &[f32], pairing: RopePairing) {
    match pairing {
        RopePairing::Normal => {
            // Four pairs of (x, y) in a register.
            let (heads, head_tail) = head.as_chunks_mut();
            let (coss, cos_tail) = cos.as_chunks();
            let (sins, sin_tail) = sin.as_chunks();
            for ((head, cos), sin) in heads.iter_mut().zip(coss).zip(sins) {
                let xy = load(head);
                let yx = _mm256_permute_ps::<0b10_11_00_01>(xy);
                let xy_cos = _mm256_mul_ps(xy, twice(load_half(cos)));
                let yx_sin = _mm256_mul_ps(yx, twice(load_half(sin)));
                // x cos - y sin in the even lanes, y cos + x sin in the odd ones.
                store(head, _mm256_addsub_ps(xy_cos, yx_sin));
            }
            scalar::rope(head_tail, cos_tail, sin_tail, pairing);
        }
        RopePairing::Neox => {
            let (x, y) = head.split_at_mut(cos.len());
            let (xs, x_tail) = x.as_chunks_mut();
            let (ys, y_tail) = y.as_chunks_mut();
            let (coss, cos_tail) = cos.as_chunks();
            let (sins, sin_tail) = sin.as_chunks();
            for (((x, y), cos), sin) in xs.iter_mut().zip(ys).zip(coss).zip(sins) {
                let (a, b, cos, sin) = (load(x), load(y), load(cos), load(sin));
                store(
                    x,
                    _mm256_sub_ps(_mm256_mul_ps(a, cos), _mm256_mul_ps(b, sin)),
                );
                store(
                    y,
                    _mm256_add_ps(_mm256_mul_ps(a, sin), _mm256_mul_ps(b, cos)),
                );
            }
            scalar::rope_neox(x_tail, y_tail, cos_tail, sin_tail);
        }
    }
}

/// `[a, b, c, d]` as `[a, a, b, b, c, c, d, d]`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn twice(v: __m128) -> __m256 {
    // The high half comes first.
    _mm256_set_m128(_mm_unpackhi_ps(v, v), _mm_unpacklo_ps(v, v))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let (xs, x_tail) = x.as_chunks();
    let (ys, y_tail) = y.as_chunks_mut();
    for (y, x) in ys.iter_mut().zip(xs) {
        let ax = _mm256_mul_ps(_mm256_set1_ps(a), load(x));
        store(y, _mm256_add_ps(load(y), ax));
    }
    scalar::axpy(a, x_tail, y_tail);
}

/// The step rounds twice, as in the scalar code.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [_mm256_setzero_ps(); REGISTERS];
    let (chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    for (a, b) in chunks.iter().zip(b_chunks) {
        let pairs = a.as_chunks().0.iter().zip(b.as_chunks().0);
        for (lane, (a, b)) in lanes.iter_mut().zip(pairs) {
            *lane = _mm256_add_ps(*lane, _mm256_mul_ps(load(a), load(b)));
        }
    }
    let tail = a_tail.iter().copied().zip(b_tail.iter().copied());
    scalar::finish_dot(store_lanes(lanes), tail)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    let mut lanes = [_mm256_setzero_ps(); REGISTERS];
    let (chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    for (a, b) in chunks.iter().zip(b_chunks) {
        let pairs = a.as_chunks().0.iter().zip(b.as_chunks().0);
        for (lane, (a, b)) in lanes.iter_mut().zip(pairs) {
            *lane = _mm256_add_ps(*lane, _mm256_mul_ps(load(a), load_f16(b)));
        }
    }
    let b_tail = b_tail.iter().map(|&b| scalar::f16_to_f32(b));
    scalar::finish_dot(store_lanes(lanes), a_tail.iter().copied().zip(b_tail))
}

/// The loop over the rows is in here, so that [`dot`] can be inlined into it.
#[target_feature(enable = "avx2,fma,f16c")]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len()).zip(out) {
        *out = dot(row, x);
    }
}
