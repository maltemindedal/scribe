//! Weight matrices, and the rows they are applied to.

use std::cell::OnceCell;

use kernels::BlockQ8_0;
use kernels::scalar::{embedding_row_q8_0, matvec, matvec_q8_0, quantize_row_q8_0};

use crate::forward::zeros;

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
    /// `x` in Q8_0. The first Q8_0 matrix makes it, and the others share it.
    q8_0: OnceCell<Vec<BlockQ8_0>>,
}

// How often the pass on this thread has quantised an [`Input`].
#[cfg(test)]
thread_local!(pub(crate) static QUANTISED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

impl<'a> Input<'a> {
    pub fn new(x: &'a [f32], n_in: usize) -> Self {
        let q8_0 = OnceCell::new();
        Input { x, n_in, q8_0 }
    }

    /// The parser has checked that a row of a Q8_0 matrix, so also `n_in`, is
    /// whole blocks.
    fn q8_0(&self) -> &[BlockQ8_0] {
        self.q8_0.get_or_init(|| {
            #[cfg(test)]
            QUANTISED.set(QUANTISED.get() + 1);
            let mut blocks = zeros(self.x.len() / 32);
            quantize_row_q8_0(self.x, &mut blocks);
            blocks
        })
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

    /// Applies the matrix to each row of `input`. A result row has `n_out`
    /// elements.
    pub fn apply(&self, input: &Input, n_out: usize) -> Vec<f32> {
        let mut out = zeros(input.x.len() / input.n_in * n_out);
        let rows = out.chunks_exact_mut(n_out);
        match self {
            Matrix::F32(w) => {
                for (x, out) in input.x.chunks_exact(input.n_in).zip(rows) {
                    matvec(w, x, out);
                }
            }
            Matrix::Q8_0(w) => {
                let x = input.q8_0().chunks_exact(input.n_in / 32);
                for (x, out) in x.zip(rows) {
                    matvec_q8_0(w, x, out);
                }
            }
        }
        out
    }
}
