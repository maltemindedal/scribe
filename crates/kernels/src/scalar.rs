//! Scalar `f32` operations for the forward pass. None of them allocates.
//!
//! Each function asserts that its slices fit together. `zip` would otherwise
//! stop at the shorter one and return a plausible wrong result.

/// Which elements of a head RoPE rotates together. The architecture decides
/// this, not the file. A wrong pairing is invisible at position 0, where every
/// angle is zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    /// Element `2i` with `2i + 1`. llama.cpp's `NORMAL`, used by `llama`.
    Normal,
    /// Element `i` with `i + n / 2`. llama.cpp's `NEOX`.
    Neox,
}

/// `sum(a[i] * b[i])`, accumulated in `f32`.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: lengths differ");
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `out[r] = sum(w[r][c] * x[c])`, with each row of `w` contiguous.
pub fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    assert!(!x.is_empty(), "matvec: empty input");
    assert_eq!(
        Some(w.len()),
        x.len().checked_mul(out.len()),
        "matvec: the weight is not out x in"
    );
    for (row, out) in w.chunks_exact(x.len()).zip(out) {
        *out = dot(row, x);
    }
}

/// `out = x * weight / sqrt(mean(x^2) + eps)`. The squares are summed in
/// `f64`, as ggml does.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert!(!x.is_empty(), "rms_norm: empty input");
    assert_eq!(x.len(), weight.len(), "rms_norm: weight length differs");
    assert_eq!(x.len(), out.len(), "rms_norm: output length differs");
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let scale = 1.0 / ((sum / x.len() as f64) as f32 + eps).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
        *out = x * scale * w;
    }
}

/// Replaces `x` with its softmax. The maximum is subtracted before `exp`, so
/// large inputs do not overflow. A NaN input makes every output NaN.
pub fn softmax(x: &mut [f32]) {
    let max = x
        .iter()
        .fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Fills `out[i]` with `base^(-i / out.len())`, the RoPE frequency of pair
/// `i` for heads of `2 * out.len()` elements. Computed in `f64`.
pub fn rope_freqs(base: f32, out: &mut [f32]) {
    let n = out.len() as f64;
    for (i, out) in out.iter_mut().enumerate() {
        *out = f64::from(base).powf(-(i as f64) / n) as f32;
    }
}

/// Rotates pair `i` of one head by `position * freqs[i]`.
pub fn rope(head: &mut [f32], position: usize, freqs: &[f32], pairing: RopePairing) {
    assert_eq!(
        Some(head.len()),
        freqs.len().checked_mul(2),
        "rope: a head needs one frequency per pair"
    );
    for (i, &freq) in freqs.iter().enumerate() {
        let (a, b) = match pairing {
            RopePairing::Normal => (2 * i, 2 * i + 1),
            RopePairing::Neox => (i, i + freqs.len()),
        };
        let (sin, cos) = (position as f64 * f64::from(freq)).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (x, y) = (head[a], head[b]);
        head[a] = x * cos - y * sin;
        head[b] = x * sin + y * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [usize; 8] = [1, 7, 31, 33, 127, 128, 129, 1000];

    /// Deterministic values in about `[-2, 2]`.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let x = (i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed * 977);
                (x >> 8) as f32 / (1u32 << 22) as f32 - 2.0
            })
            .collect()
    }

    #[track_caller]
    fn close(got: f32, want: f64, scale: f64) {
        let err = (f64::from(got) - want).abs();
        assert!(err <= 1e-5 * scale, "got {got}, want {want}");
    }

    #[test]
    fn matvec_matches_f64() {
        for n in SIZES {
            let (w, x) = (values(3 * n, 1), values(n, 2));
            let mut out = [0.0; 3];
            matvec(&w, &x, &mut out);
            for (r, got) in out.into_iter().enumerate() {
                let terms = (0..n).map(|c| f64::from(w[r * n + c]) * f64::from(x[c]));
                let scale = terms.clone().map(f64::abs).sum::<f64>();
                close(got, terms.sum(), scale);
            }
        }
    }

    #[test]
    fn rms_norm_matches_f64_with_eps_inside_the_root() {
        for n in SIZES {
            for eps in [1e-5f32, 0.5] {
                let (x, w) = (values(n, 3), values(n, 4));
                let mut out = vec![0.0; n];
                rms_norm(&x, &w, eps, &mut out);
                let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n as f64;
                for i in 0..n {
                    let want = f64::from(x[i]) * f64::from(w[i]) / (mean + f64::from(eps)).sqrt();
                    close(out[i], want, want.abs());
                }
            }
        }
    }

    #[test]
    fn softmax_matches_f64_and_survives_large_inputs() {
        for n in SIZES {
            for shift in [0.0f32, 1000.0] {
                let x: Vec<f32> = values(n, 5).iter().map(|v| v + shift).collect();
                let mut out = x.clone();
                softmax(&mut out);
                let sum: f64 = x.iter().map(|&v| f64::from(v - x[0]).exp()).sum();
                for i in 0..n {
                    let want = f64::from(x[i] - x[0]).exp() / sum;
                    close(out[i], want, want);
                }
            }
        }
    }

    #[test]
    fn softmax_does_not_hide_nan() {
        let mut x = [1.0, f32::NAN, 2.0];
        softmax(&mut x);
        assert!(x.iter().all(|v| v.is_nan()), "{x:?}");
    }

    #[test]
    fn silu_matches_f64() {
        for x in values(1000, 6).into_iter().chain([-80.0, 0.0, 80.0]) {
            let v = f64::from(x);
            let want = v / (1.0 + (-v).exp());
            close(silu(x), want, want.abs());
        }
    }

    #[test]
    fn rope_freqs_are_the_published_formula() {
        let mut freqs = [0.0; 4];
        rope_freqs(10_000.0, &mut freqs);
        assert_eq!(freqs, [1.0, 0.1, 0.01, 0.001]);
    }

    #[test]
    fn rope_rotates_the_named_pairs() {
        // One quarter turn: (x, y) becomes (-y, x).
        let freqs = [std::f32::consts::FRAC_PI_2; 2];
        for (pairing, want) in [
            (RopePairing::Normal, [-2.0, 1.0, -4.0, 3.0]),
            (RopePairing::Neox, [-3.0, -4.0, 1.0, 2.0]),
        ] {
            let mut head = [1.0, 2.0, 3.0, 4.0];
            rope(&mut head, 1, &freqs, pairing);
            for (got, want) in head.into_iter().zip(want) {
                close(got, want, 1.0);
            }
        }
    }

    #[test]
    fn rope_is_the_identity_at_zero_and_relative_elsewhere() {
        let mut freqs = [0.0; 6];
        rope_freqs(10_000.0, &mut freqs);
        for pairing in [RopePairing::Normal, RopePairing::Neox] {
            let at = |seed, position| {
                let mut head = values(12, seed);
                rope(&mut head, position, &freqs, pairing);
                head
            };
            assert_eq!(at(7, 0), values(12, 7));
            // dot(rope(q, m), rope(k, n)) depends only on m - n.
            let near = dot(&at(7, 9), &at(8, 4));
            let far = dot(&at(7, 505), &at(8, 500));
            assert!((near - far).abs() < 1e-4, "{near} {far}");
            let other = dot(&at(7, 9), &at(8, 5));
            assert!((near - other).abs() > 1e-3, "{near} {other}");
        }
    }
}
