# `mapfile`

These rules add to the [root `AGENTS.md`](../../AGENTS.md).

- `unsafe` is allowed here, for the one `mmap` call. Keep it behind a safe
  function.
- `Cargo.toml` has a copy of the workspace lint tables without `unsafe_code`.
  Change it together with the root `Cargo.toml`.
- Depend on no workspace crate, in tests either. This crate must not be able to
  name a type that borrows the mapping
  ([ADR 0004](../../docs/architecture/decisions/0004-mapfile-and-safe-open.md)).
- The doc comments in `src/lib.rs` own the facts about where each mapping flag
  applies. Other files link to them.
