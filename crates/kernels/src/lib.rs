//! Block layouts for ggml tensors, scalar operations in `f32` and Q8_0 and
//! dequantisers ([`scalar`]), and NEON and AVX2 versions of the vector
//! operations ([`Kernels`]). SIMD kernels for Q8_0, other quantised products
//! and the thread pool are not built yet.
//!
//! This crate is allowed to use `unsafe`. `mapfile` is the other crate. Here it
//! is in three places: [`cast_blocks`], the loads and stores of the SIMD
//! kernels, and the calls through the table in [`Kernels`].

pub mod attention;
#[cfg(target_arch = "x86_64")]
mod avx2;
mod block;
mod dequantize;
mod dispatch;
mod expf;
mod float16;
#[cfg(target_arch = "aarch64")]
mod neon;
mod q8_0;
pub mod scalar;

pub use block::{
    Block, BlockCastError, BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0,
    BlockQ5_1, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K, cast_blocks,
};

pub use dispatch::{Isa, Kernels};

/// Test fixtures for other crates: a block type, which needs an `unsafe impl`,
/// and a table of kernels, whose fields are private. Enabled by the `testing`
/// feature.
#[cfg(feature = "testing")]
pub mod testing {
    use std::cell::Cell;

    use crate::Kernels;
    use crate::scalar;

    /// A one-byte block whose id, 999, is not a ggml type id.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct UnknownIdBlock(pub u8);

    // SAFETY: `repr(C)` around one `u8`: alignment 1, no padding, and every
    // bit pattern is valid.
    unsafe impl crate::Block for UnknownIdBlock {
        const ID: u32 = 999;
    }

    /// How often each operation of a table ran.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Calls {
        pub swiglu: usize,
        pub rms_norm: usize,
        pub rope: usize,
        pub axpy: usize,
        pub dot: usize,
        pub matvec: usize,
        /// `exp`, `softmax`, `silu` and `dot_f16`.
        pub others: usize,
    }

    thread_local!(static CALLS: Cell<Calls> = Cell::default());

    fn count(add: impl FnOnce(&mut Calls)) {
        let mut calls = CALLS.get();
        add(&mut calls);
        CALLS.set(calls);
    }

    /// The scalar kernels, which count their calls. All tables give the same
    /// bits, so a result does not show which one made it.
    static COUNTING: Kernels = Kernels {
        isa: crate::Isa::Scalar,
        exp: |x| {
            count(|calls| calls.others += 1);
            Kernels::scalar().exp(x);
        },
        softmax: |x| {
            count(|calls| calls.others += 1);
            scalar::softmax(x);
        },
        silu: |x| {
            count(|calls| calls.others += 1);
            Kernels::scalar().silu(x);
        },
        swiglu: |gate, up, out| {
            count(|calls| calls.swiglu += 1);
            scalar::swiglu(gate, up, out);
        },
        rms_norm: |x, weight, eps, out| {
            count(|calls| calls.rms_norm += 1);
            scalar::rms_norm(x, weight, eps, out);
        },
        rope: |head, cos, sin, pairing| {
            count(|calls| calls.rope += 1);
            scalar::rope(head, cos, sin, pairing);
        },
        axpy: |a, x, y| {
            count(|calls| calls.axpy += 1);
            scalar::axpy(a, x, y);
        },
        dot: |a, b| {
            count(|calls| calls.dot += 1);
            scalar::dot(a, b)
        },
        dot_f16: |a, b| {
            count(|calls| calls.others += 1);
            scalar::dot_f16(a, b)
        },
        matvec: |w, x, out| {
            count(|calls| calls.matvec += 1);
            scalar::matvec(w, x, out);
        },
    };

    /// Gives `run` a table and returns how often `run` called each of its
    /// operations on this thread.
    pub fn count_calls(run: impl FnOnce(&'static Kernels)) -> Calls {
        CALLS.set(Calls::default());
        run(&COUNTING);
        CALLS.get()
    }
}
