//! Weight matrices, and the rows they are applied to.

use kernels::scalar::{embedding_row_q8_0, matvec_q8_0, quantize_row_q8_0};
use kernels::{BlockQ8_0, Kernels};

/// A matrix in the form the pass computes with. Each row is contiguous and has
/// one element per input.
#[derive(Clone, Debug)]
pub(crate) enum Matrix {
    /// F32 as it is in the file, and F16 and BF16 decoded.
    F32(Vec<f32>),
    /// The blocks of the file.
    Q8_0(Vec<BlockQ8_0>),
}

/// Rows of `n_in` activations that one or more matrices are applied to.
pub(crate) struct Input<'a> {
    x: &'a [f32],
    n_in: usize,
    /// What the `f32` matrices are applied with.
    kernels: &'static Kernels,
    /// Room for `x` in Q8_0.
    blocks: &'a mut [BlockQ8_0],
    /// The first Q8_0 matrix fills `blocks`, and the others share it.
    quantised: bool,
}

// How often the pass on this thread has quantised an [`Input`].
#[cfg(test)]
thread_local!(pub(crate) static QUANTISED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

impl<'a> Input<'a> {
    /// `blocks` has room for at least the whole blocks of `x`. Its contents do
    /// not matter.
    pub fn new(
        x: &'a [f32],
        n_in: usize,
        kernels: &'static Kernels,
        blocks: &'a mut [BlockQ8_0],
    ) -> Self {
        Input {
            x,
            n_in,
            kernels,
            blocks,
            quantised: false,
        }
    }

    /// The parser has checked that a row of a Q8_0 matrix, so also `n_in`, is
    /// whole blocks.
    fn q8_0(&mut self) -> &[BlockQ8_0] {
        let blocks = &mut self.blocks[..self.x.len() / 32];
        if !self.quantised {
            #[cfg(test)]
            QUANTISED.set(QUANTISED.get() + 1);
            quantize_row_q8_0(self.x, blocks);
            self.quantised = true;
        }
        blocks
    }
}

impl Matrix {
    /// Writes row `row` to `out`, which has the length of a row.
    pub fn row(&self, row: usize, out: &mut [f32]) {
        match self {
            Matrix::F32(w) => out.copy_from_slice(&w[row * out.len()..][..out.len()]),
            Matrix::Q8_0(w) => embedding_row_q8_0(w, row, out),
        }
    }

    /// Applies the matrix to each row of `input`, of which there is at least
    /// one. `out` gets as many rows.
    pub fn apply(&self, input: &mut Input, out: &mut [f32]) {
        let n_out = out.len() / (input.x.len() / input.n_in);
        let rows = out.chunks_exact_mut(n_out);
        match self {
            Matrix::F32(w) => {
                for (x, out) in input.x.chunks_exact(input.n_in).zip(rows) {
                    input.kernels.matvec(w, x, out);
                }
            }
            Matrix::Q8_0(w) => {
                let n_in = input.n_in;
                for (x, out) in input.q8_0().chunks_exact(n_in / 32).zip(rows) {
                    matvec_q8_0(w, x, out);
                }
            }
        }
    }

    /// The bytes of its values.
    pub fn bytes(&self) -> usize {
        match self {
            Matrix::F32(w) => size_of_val(&w[..]),
            Matrix::Q8_0(w) => size_of_val(&w[..]),
        }
    }
}
