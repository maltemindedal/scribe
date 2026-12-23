# `kernels`

These rules add to the [root `AGENTS.md`](../../AGENTS.md).

- `unsafe` is allowed here. Keep it behind a safe function, and in an
  `unsafe fn` put each unsafe operation in its own `unsafe` block.
- `Cargo.toml` has a copy of the workspace lint tables without `unsafe_code`.
  Change it together with the root `Cargo.toml`.
- Nothing here may know about files or models: no dependency on `gguf` or
  `model`, in tests either.
- Turn on the feature `testing` only from `[dev-dependencies]`.
- [`docs/numerics.md`](../../docs/numerics.md) states the precision of each
  operation. Change it in the same PR as the operation.
