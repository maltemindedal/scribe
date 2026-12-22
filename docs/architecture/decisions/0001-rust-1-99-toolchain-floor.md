# 0001: Rust 1.99 as the minimum toolchain

- **Status:** Accepted. The [note of 2026-12-22](#note-2026-12-22) corrects the
  reason. The pin stands.
- **Source:** [issue #2](https://github.com/maltemindedal/scribe/issues/2),
  implemented in [PR #46](https://github.com/maltemindedal/scribe/pull/46)

## Context

Scribe's planned kernels use SIMD intrinsics and floating-point operations
that only recent stable Rust provides.

## Decision

The workspace sets `rust-version = "1.99"` with edition 2024 and resolver 3 in
[`Cargo.toml`](../../../Cargo.toml), and
[`rust-toolchain.toml`](../../../rust-toolchain.toml) pins the `1.99` channel
with `rustfmt` and `clippy`.

Issue #2 gives the reason: 1.99 is needed for `vdotq_s32`, the `algebraic_*`
float operations, and AVX-512/VNNI intrinsics.

## Consequences

- Contributors and CI use exactly the pinned toolchain; rustup installs it
  automatically.
- Older toolchains cannot build the workspace.

## Note, 2026-12-22

The reason quoted from issue #2 is wrong: none of the three needs 1.99.
[`vdotq_s32`](https://doc.rust-lang.org/stable/core/arch/aarch64/fn.vdotq_s32.html)
and the [`algebraic_*`](https://doc.rust-lang.org/stable/std/primitive.f32.html)
operations are stable since 1.98.0, and the AVX-512/VNNI intrinsics, such as
[`_mm512_dpbusd_epi32`](https://doc.rust-lang.org/stable/core/arch/x86_64/fn._mm512_dpbusd_epi32.html),
since 1.89.0. The decision does not change. 1.99 has all three, and
contributors and CI still use one pinned toolchain.
