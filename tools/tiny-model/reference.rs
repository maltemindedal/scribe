//! llama.cpp's results for the generated model, and the check against them.
//!
//! The `compare` binary averages over all positions, accepts an NMSE below
//! 1e-2, and expects only what the reference index lists. This check needs
//! more: it names every tensor and shape it expects, and holds each position
//! to a tighter bound.

use std::path::PathBuf;

use bench::dump::{Dump, Tensor};

use super::tiny_model::{N_EMBD, N_LAYER, N_VOCAB};

/// The bound for accepting the forward pass, set before its first run (#98).
pub const ACCEPT: f64 = 1e-4;
/// The bound for the correct pass, set after that run measured 3e-12. It is
/// tight enough to notice a cast to `f16`.
pub const ROUNDING: f64 = 1e-9;

/// One position of one tensor that is not within the bound.
#[derive(Clone, Debug, PartialEq)]
pub struct Miss {
    pub tensor: String,
    pub position: usize,
    pub nmse: f64,
}

/// The committed tensors for `n` positions, in the order they are computed.
fn expected(n: usize) -> Vec<(String, [usize; 4])> {
    let embd = [N_EMBD as usize, n, 1, 1];
    let mut out: Vec<_> = (0..N_LAYER).map(|i| (format!("l_out-{i}"), embd)).collect();
    out.push(("result_norm".into(), embd));
    out.push(("logits".into(), [N_VOCAB as usize, n, 1, 1]));
    out
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

pub fn ids_text(n: usize) -> String {
    let path = repo_root().join(format!("tools/llama.cpp/tokens/scribe-tiny-f32-{n}.txt"));
    std::fs::read_to_string(path).unwrap()
}

/// Compares every position of every committed tensor on its own, so that one
/// wrong position cannot hide in an average. Returns the misses in the order
/// the tensors are computed. Panics when either side lacks a tensor or has
/// the wrong shape.
pub fn misses(n: usize, bound: f64, test: impl Fn(&str) -> Option<Tensor>) -> Vec<Miss> {
    assert!(n > 0);
    let dir = repo_root().join("tools/tiny-model/reference");
    let reference = Dump::open(dir.join(n.to_string())).unwrap();
    let mut out = Vec::new();
    for (name, ne) in expected(n) {
        let r = reference.read(&name).unwrap();
        let t = test(&name).unwrap_or_else(|| panic!("no `{name}` in the test results"));
        assert_eq!((r.ne, t.ne), (ne, ne), "shape of `{name}`");
        assert_eq!((r.data.len(), t.data.len()), (ne[0] * n, ne[0] * n));
        for position in 0..n {
            let row = position * ne[0]..(position + 1) * ne[0];
            let (r, t) = (&r.data[row.clone()], &t.data[row]);
            assert!(r.iter().any(|v| *v != 0.0), "`{name}` reference is zero");
            let nmse = bench::compare::compare(r, t).nmse;
            // A NaN is a miss.
            if nmse.is_nan() || nmse >= bound {
                out.push(Miss {
                    tensor: name.clone(),
                    position,
                    nmse,
                });
            }
        }
    }
    out
}
