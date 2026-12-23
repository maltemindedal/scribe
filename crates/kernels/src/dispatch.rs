//! Picks the vector kernels for this CPU, once.
//!
//! [`Kernels`] is a table of function pointers. A SIMD kernel may run only on
//! a CPU that has its instructions, so its pointer is `unsafe` and private to
//! this crate, and [`Kernels::detected`] is the only function that gives out a
//! table with such pointers.

use std::ffi::OsStr;
use std::fmt;
use std::sync::OnceLock;

use crate::scalar::{self, RopePairing, expf, silu};

/// The instructions that a table of [`Kernels`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// No `core::arch` instructions. The compiler can still use vector
    /// registers that every CPU of the target has.
    Scalar,
    /// 128-bit registers on aarch64.
    Neon,
    /// 256-bit registers on x86-64, with FMA and F16C.
    Avx2,
}

impl Isa {
    /// The name in the `mode` of a dump.
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Neon => "neon",
            Isa::Avx2 => "avx2",
        }
    }
}

/// The vector operations of the forward pass, for one instruction set.
///
/// Every table returns the same bits for the same input, apart from the sign
/// and payload of a NaN (`docs/numerics.md`). An operation panics when its
/// slices do not fit together, as the function in [`scalar`] does.
///
/// Safety invariant: a table whose functions need CPU features exists only in
/// a `static` that [`detected`](Self::detected) returns after it found them.
pub struct Kernels {
    pub(crate) isa: Isa,
    pub(crate) exp: unsafe fn(&mut [f32]),
    pub(crate) softmax: unsafe fn(&mut [f32]),
    pub(crate) silu: unsafe fn(&mut [f32]),
    pub(crate) swiglu: unsafe fn(&[f32], &[f32], &mut [f32]),
    pub(crate) rms_norm: unsafe fn(&[f32], &[f32], f32, &mut [f32]),
    pub(crate) rope: unsafe fn(&mut [f32], &[f32], &[f32], RopePairing),
    pub(crate) axpy: unsafe fn(f32, &[f32], &mut [f32]),
    pub(crate) dot: unsafe fn(&[f32], &[f32]) -> f32,
    pub(crate) dot_f16: unsafe fn(&[f32], &[u16]) -> f32,
    pub(crate) matvec: unsafe fn(&[f32], &[f32], &mut [f32]),
}

static SCALAR: Kernels = Kernels {
    isa: Isa::Scalar,
    exp: |x| x.iter_mut().for_each(|x| *x = expf(*x)),
    softmax: scalar::softmax,
    silu: |x| x.iter_mut().for_each(|x| *x = silu(*x)),
    swiglu: scalar::swiglu,
    rms_norm: scalar::rms_norm,
    rope: scalar::rope,
    axpy: scalar::axpy,
    dot: scalar::dot,
    dot_f16: scalar::dot_f16,
    matvec: scalar::matvec,
};

impl Kernels {
    /// The kernels that Scribe runs: the [`detected`](Self::detected) ones, or
    /// the [`scalar`](Self::scalar) ones if `SCRIBE_FORCE_SCALAR` asks for them.
    /// The variable is read on the first call and never again.
    pub fn active() -> &'static Kernels {
        static ACTIVE: OnceLock<&Kernels> = OnceLock::new();
        ACTIVE.get_or_init(|| {
            match forces_scalar(std::env::var_os("SCRIBE_FORCE_SCALAR").as_deref()) {
                true => Kernels::scalar(),
                false => Kernels::detected(),
            }
        })
    }

    pub fn scalar() -> &'static Kernels {
        &SCALAR
    }

    /// The fastest kernels this CPU can run, whatever the environment says.
    pub fn detected() -> &'static Kernels {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return &crate::neon::KERNELS;
        }
        #[cfg(target_arch = "x86_64")]
        if x86_64_isa(
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("fma"),
            is_x86_feature_detected!("f16c"),
        ) == Isa::Avx2
        {
            return &crate::avx2::KERNELS;
        }
        &SCALAR
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// `x[i] = e^x[i]`, as [`scalar::expf`].
    pub fn exp(&self, x: &mut [f32]) {
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.exp)(x) }
    }

    /// See [`scalar::softmax`].
    pub fn softmax(&self, x: &mut [f32]) {
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.softmax)(x) }
    }

    /// `x[i] = silu(x[i])`, as [`scalar::silu`].
    pub fn silu(&self, x: &mut [f32]) {
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.silu)(x) }
    }

    /// See [`scalar::swiglu`].
    pub fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        assert_eq!(gate.len(), up.len(), "swiglu: up length differs");
        assert_eq!(gate.len(), out.len(), "swiglu: output length differs");
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.swiglu)(gate, up, out) }
    }

    /// See [`scalar::rms_norm`].
    pub fn rms_norm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        assert!(!x.is_empty(), "rms_norm: empty input");
        assert_eq!(x.len(), weight.len(), "rms_norm: weight length differs");
        assert_eq!(x.len(), out.len(), "rms_norm: output length differs");
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.rms_norm)(x, weight, eps, out) }
    }

    /// See [`scalar::rope`].
    pub fn rope(&self, head: &mut [f32], cos: &[f32], sin: &[f32], pairing: RopePairing) {
        assert!(
            Some(head.len()) == cos.len().checked_mul(2) && cos.len() == sin.len(),
            "rope: a head needs one cosine and one sine per pair"
        );
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.rope)(head, cos, sin, pairing) }
    }

    /// See [`scalar::axpy`].
    pub fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len(), "axpy: lengths differ");
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.axpy)(a, x, y) }
    }

    /// See [`scalar::dot`].
    pub fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "dot: lengths differ");
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.dot)(a, b) }
    }

    /// See [`scalar::dot_f16`].
    pub fn dot_f16(&self, a: &[f32], b: &[u16]) -> f32 {
        assert_eq!(a.len(), b.len(), "dot_f16: lengths differ");
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.dot_f16)(a, b) }
    }

    /// See [`scalar::matvec`].
    pub fn matvec(&self, w: &[f32], x: &[f32], out: &mut [f32]) {
        assert!(!x.is_empty(), "matvec: empty input");
        assert_eq!(
            Some(w.len()),
            x.len().checked_mul(out.len()),
            "matvec: the weight is not out x in"
        );
        // SAFETY: by the invariant of `Kernels`, this CPU has the features.
        unsafe { (self.matvec)(w, x, out) }
    }
}

/// The addresses of the functions say nothing, so this prints the name only.
impl fmt::Debug for Kernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Kernels").field(&self.isa).finish()
    }
}

/// Whether a value of `SCRIBE_FORCE_SCALAR` turns SIMD off. Every value does,
/// except an empty one and `0`, so that `true` or a typing error does not leave
/// SIMD on.
fn forces_scalar(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| !value.is_empty() && value != "0")
}

/// The AVX2 kernels also use FMA and F16C. A CPU, or more often a virtual
/// machine, can have AVX2 without one of them.
#[cfg(any(target_arch = "x86_64", test))]
fn x86_64_isa(avx2: bool, fma: bool, f16c: bool) -> Isa {
    match avx2 && fma && f16c {
        true => Isa::Avx2,
        false => Isa::Scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_empty_value_and_0_leave_simd_on() {
        for value in [None, Some(""), Some("0")] {
            assert!(!forces_scalar(value.map(OsStr::new)), "{value:?}");
        }
        for value in ["1", "true", "yes", "false", " ", "00"] {
            assert!(forces_scalar(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn avx2_needs_all_three_features() {
        for features in 0..8 {
            let [avx2, fma, f16c] = [1, 2, 4].map(|bit| features & bit != 0);
            let want = if features == 7 {
                Isa::Avx2
            } else {
                Isa::Scalar
            };
            assert_eq!(x86_64_isa(avx2, fma, f16c), want, "{avx2} {fma} {f16c}");
        }
    }

    /// Reads the variable of this test process and does not change it.
    #[test]
    fn the_active_kernels_follow_the_environment() {
        let forced = forces_scalar(std::env::var_os("SCRIBE_FORCE_SCALAR").as_deref());
        let want = if forced {
            Kernels::scalar()
        } else {
            Kernels::detected()
        };
        assert_eq!(Kernels::active().isa(), want.isa());
    }
}
