//! The vector operations of [`Kernels`] in NEON, with the bits of the scalar
//! ones.
//!
//! Every function here has the same `#[target_feature]`. The compiler inlines a
//! function only where its features are on, so a caller that lacks one of them,
//! such as a loop over rows, would pay a call per register. `tests/codegen.rs`
//! checks both the attributes and the calls.
//!
//! Only the loads and stores are `unsafe`. Each takes an array, so it cannot
//! go past the end of a slice.

use core::arch::aarch64::*;

use crate::dispatch::{Isa, Kernels};
use crate::expf::{C1, C2, C3, C4, C5, LN2_HI, LN2_LO, ROUND};
use crate::scalar::{self, LANES, RopePairing};

/// Only for a CPU that has the features below.
pub(crate) static KERNELS: Kernels = Kernels {
    isa: Isa::Neon,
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
const WIDTH: usize = 4;
/// Registers that hold the 16 running values of a reduction.
const REGISTERS: usize = LANES / WIDTH;

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[f32; WIDTH]) -> float32x4_t {
    // SAFETY: `x` is the 16 bytes that are read. Any alignment will do.
    unsafe { vld1q_f32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store(out: &mut [f32; WIDTH], v: float32x4_t) {
    // SAFETY: `out` is the 16 bytes that are written. Any alignment will do.
    unsafe { vst1q_f32(out.as_mut_ptr(), v) }
}

/// The elements with an even index, then those with an odd one.
#[inline]
#[target_feature(enable = "neon")]
fn load_pairs(x: &[f32; 2 * WIDTH]) -> float32x4x2_t {
    // SAFETY: `x` is the 32 bytes that are read. Any alignment will do.
    unsafe { vld2q_f32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_pairs(out: &mut [f32; 2 * WIDTH], v: float32x4x2_t) {
    // SAFETY: `out` is the 32 bytes that are written. Any alignment will do.
    unsafe { vst2q_f32(out.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_f16(x: &[u16; WIDTH]) -> float32x4_t {
    // SAFETY: `x` is the 8 bytes that are read. Any alignment will do.
    let bits = unsafe { vld1_u16(x.as_ptr()) };
    vcvt_f32_f16(vreinterpret_f16_u16(bits))
}

#[inline]
#[target_feature(enable = "neon")]
fn store_lanes(v: [float32x4_t; REGISTERS]) -> [f32; LANES] {
    let mut lanes = [0.0; LANES];
    for (lanes, v) in lanes.as_chunks_mut().0.iter_mut().zip(v) {
        store(lanes, v);
    }
    lanes
}

/// [`scalar::expf`] in each lane. The comments are there.
#[inline]
#[target_feature(enable = "neon")]
fn expf(x: float32x4_t) -> float32x4_t {
    let round = vdupq_n_f32(ROUND);
    let z = vfmaq_f32(round, x, vdupq_n_f32(std::f32::consts::LOG2_E));
    let n = vsubq_f32(z, round);
    let b = vfmsq_f32(x, n, vdupq_n_f32(LN2_HI));
    let b = vfmsq_f32(b, n, vdupq_n_f32(LN2_LO));
    let u = vmulq_f32(b, b);
    let high = vfmaq_f32(vdupq_n_f32(C4), vdupq_n_f32(C5), b);
    let low = vfmaq_f32(vdupq_n_f32(C2), vdupq_n_f32(C3), b);
    let j = vfmaq_f32(vmulq_n_f32(b, C1), vfmaq_f32(low, high, u), u);

    let e = vshlq_n_u32::<23>(vreinterpretq_u32_f32(z));
    let one = vreinterpretq_u32_f32(vdupq_n_f32(1.0));
    let k = vreinterpretq_f32_u32(vaddq_u32(e, one));
    let near = vfmaq_f32(k, k, j);
    // Compares magnitudes. False for NaN, which `near` keeps.
    let far = vcagtq_f32(n, vdupq_n_f32(126.0));
    if vmaxvq_u32(far) == 0 {
        return near;
    }
    let d = vbicq_u32(vdupq_n_u32(0x8200_0000), vcgtzq_f32(n));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(vdupq_n_u32(0x7f00_0000), d));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    let in_two_steps = vmulq_f32(vfmaq_f32(s2, s2, j), s1);
    // `s1` is 2^127 or 2^-125, so its square is infinity or 0.
    let out = vcagtq_f32(n, vdupq_n_f32(192.0));
    let far_value = vbslq_f32(out, vmulq_f32(s1, s1), in_two_steps);
    vbslq_f32(far, far_value, near)
}

#[target_feature(enable = "neon")]
fn exp(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, expf(load(x)));
    }
    for x in tail {
        *x = scalar::expf(*x);
    }
}

#[target_feature(enable = "neon")]
fn softmax(x: &mut [f32]) {
    let max = largest(x);
    if scalar::is_masked(x, max) {
        x.fill(0.0);
        return;
    }
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, expf(vsubq_f32(load(x), vdupq_n_f32(max))));
    }
    for x in tail {
        *x = scalar::expf(*x - max);
    }
    let sum = sum(x);
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, vdivq_f32(load(x), vdupq_n_f32(sum)));
    }
    for x in tail {
        *x /= sum;
    }
}

/// The largest element, or another one or `-inf` if there is a NaN. Then every
/// result of the softmax is NaN, whatever this returns.
#[inline]
#[target_feature(enable = "neon")]
fn largest(x: &[f32]) -> f32 {
    let mut lanes = [vdupq_n_f32(f32::NEG_INFINITY); REGISTERS];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (lane, x) in lanes.iter_mut().zip(x.as_chunks().0) {
            *lane = vmaxq_f32(*lane, load(x));
        }
    }
    let start = f32::NEG_INFINITY;
    let larger = scalar::larger;
    scalar::finish(store_lanes(lanes), tail, start, larger, larger)
}

#[inline]
#[target_feature(enable = "neon")]
fn sum(x: &[f32]) -> f32 {
    let mut lanes = [vdupq_n_f32(0.0); REGISTERS];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (lane, x) in lanes.iter_mut().zip(x.as_chunks().0) {
            *lane = vaddq_f32(*lane, load(x));
        }
    }
    let add = |a, b| a + b;
    scalar::finish(store_lanes(lanes), tail, 0.0, add, add)
}

/// `x / (1 + e^-x)`.
#[inline]
#[target_feature(enable = "neon")]
fn silu_lanes(x: float32x4_t) -> float32x4_t {
    vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), expf(vnegq_f32(x))))
}

#[target_feature(enable = "neon")]
fn silu(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut();
    for x in chunks {
        store(x, silu_lanes(load(x)));
    }
    for x in tail {
        *x = scalar::silu(*x);
    }
}

#[target_feature(enable = "neon")]
fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let (gates, gate_tail) = gate.as_chunks();
    let (ups, up_tail) = up.as_chunks();
    let (outs, out_tail) = out.as_chunks_mut();
    for ((out, gate), up) in outs.iter_mut().zip(gates).zip(ups) {
        store(out, vmulq_f32(silu_lanes(load(gate)), load(up)));
    }
    scalar::swiglu(gate_tail, up_tail, out_tail);
}

#[target_feature(enable = "neon")]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let scale = scalar::rms_scale(sum_of_squares(x), x.len(), eps);
    let (xs, x_tail) = x.as_chunks();
    let (weights, weight_tail) = weight.as_chunks();
    let (outs, out_tail) = out.as_chunks_mut();
    for ((out, x), weight) in outs.iter_mut().zip(xs).zip(weights) {
        store(out, vmulq_f32(vmulq_n_f32(load(x), scale), load(weight)));
    }
    for ((out, x), weight) in out_tail.iter_mut().zip(x_tail).zip(weight_tail) {
        *out = x * scale * weight;
    }
}

/// The squares are `f32` and the running values `f64`.
#[inline]
#[target_feature(enable = "neon")]
fn sum_of_squares(x: &[f32]) -> f64 {
    let mut pairs = [vdupq_n_f64(0.0); LANES / 2];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for x in chunks {
        for (pair, x) in pairs.as_chunks_mut::<2>().0.iter_mut().zip(x.as_chunks().0) {
            let x = load(x);
            let square = vmulq_f32(x, x);
            pair[0] = vaddq_f64(pair[0], vcvt_f64_f32(vget_low_f32(square)));
            pair[1] = vaddq_f64(pair[1], vcvt_high_f64_f32(square));
        }
    }
    let mut lanes = [0.0; LANES];
    for (lanes, pair) in lanes.as_chunks_mut().0.iter_mut().zip(pairs) {
        *lanes = [vgetq_lane_f64::<0>(pair), vgetq_lane_f64::<1>(pair)];
    }
    scalar::finish(lanes, tail, 0.0, scalar::add_square, |a, b| a + b)
}

#[target_feature(enable = "neon")]
fn rope(head: &mut [f32], cos: &[f32], sin: &[f32], pairing: RopePairing) {
    let (coss, cos_tail) = cos.as_chunks();
    let (sins, sin_tail) = sin.as_chunks();
    match pairing {
        RopePairing::Normal => {
            let (heads, head_tail) = head.as_chunks_mut();
            for ((head, cos), sin) in heads.iter_mut().zip(coss).zip(sins) {
                let float32x4x2_t(x, y) = load_pairs(head);
                let (x, y) = rotate(x, y, load(cos), load(sin));
                store_pairs(head, float32x4x2_t(x, y));
            }
            scalar::rope(head_tail, cos_tail, sin_tail, pairing);
        }
        RopePairing::Neox => {
            let (x, y) = head.split_at_mut(cos.len());
            let (xs, x_tail) = x.as_chunks_mut();
            let (ys, y_tail) = y.as_chunks_mut();
            for (((x, y), cos), sin) in xs.iter_mut().zip(ys).zip(coss).zip(sins) {
                let (a, b) = rotate(load(x), load(y), load(cos), load(sin));
                store(x, a);
                store(y, b);
            }
            scalar::rope_neox(x_tail, y_tail, cos_tail, sin_tail);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn rotate(
    x: float32x4_t,
    y: float32x4_t,
    cos: float32x4_t,
    sin: float32x4_t,
) -> (float32x4_t, float32x4_t) {
    (
        vsubq_f32(vmulq_f32(x, cos), vmulq_f32(y, sin)),
        vaddq_f32(vmulq_f32(x, sin), vmulq_f32(y, cos)),
    )
}

#[target_feature(enable = "neon")]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let (xs, x_tail) = x.as_chunks();
    let (ys, y_tail) = y.as_chunks_mut();
    for (y, x) in ys.iter_mut().zip(xs) {
        store(y, vaddq_f32(load(y), vmulq_n_f32(load(x), a)));
    }
    scalar::axpy(a, x_tail, y_tail);
}

/// The step rounds twice, as in the scalar code. A fused one is not faster:
/// with four registers, both wait for the addition before.
#[inline]
#[target_feature(enable = "neon")]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [vdupq_n_f32(0.0); REGISTERS];
    let (chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    for (a, b) in chunks.iter().zip(b_chunks) {
        let pairs = a.as_chunks().0.iter().zip(b.as_chunks().0);
        for (lane, (a, b)) in lanes.iter_mut().zip(pairs) {
            *lane = vaddq_f32(*lane, vmulq_f32(load(a), load(b)));
        }
    }
    let tail = a_tail.iter().copied().zip(b_tail.iter().copied());
    scalar::finish_dot(store_lanes(lanes), tail)
}

#[target_feature(enable = "neon")]
fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    let mut lanes = [vdupq_n_f32(0.0); REGISTERS];
    let (chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    for (a, b) in chunks.iter().zip(b_chunks) {
        let pairs = a.as_chunks().0.iter().zip(b.as_chunks().0);
        for (lane, (a, b)) in lanes.iter_mut().zip(pairs) {
            *lane = vaddq_f32(*lane, vmulq_f32(load(a), load_f16(b)));
        }
    }
    let b_tail = b_tail.iter().map(|&b| scalar::f16_to_f32(b));
    scalar::finish_dot(store_lanes(lanes), a_tail.iter().copied().zip(b_tail))
}

/// The loop over the rows is in here, so that [`dot`] can be inlined into it.
#[target_feature(enable = "neon")]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len()).zip(out) {
        *out = dot(row, x);
    }
}
