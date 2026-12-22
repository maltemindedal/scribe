# Fetch test models

`cargo xtask models fetch` downloads the GGUF files pinned in `crates/xtask/models.toml` and verifies each file's size and SHA-256. Running it again is a no-op.

## Sub-features

- `model-fixture` uses a copy of the xtask source, synthetic pins and a local curl stand-in. It exercises argument parsing, SHA-256, cache links, corruption recovery, transfer limits and locking without network access.
- `fetch-ci` fetches the four-file `ci` set (about 810 MB).
- `fetch-all` adds the large reference models (`--set all`).
- `fetch-idempotent` reports `ok <file> (already present)` on a re-run.

## How to get to it (user POV)

- Run `cargo xtask models fetch [--set ci|all] [--cache-dir DIR]`. Models go to `models/` or `$SCRIBE_MODELS`.

## Driving it with verify.sh

- **Offline fixture.** Run `verify.sh model-fixture` without downloading models. Two scratch directories must link to the same read-only cached `abc`. Replacing one link with `abd` must give exit 1 and a checksum mismatch. The corrupt copy and the other link must remain intact. Removing the copy and retrying restores the link. A link to a missing cache is repaired the same way. Up to here the fake curl must run exactly once per pin. Inspect `fixture-corrupt.stderr`, `fixture-repair.stdout` and the private `fixture.*` directory.
- **Limits and locking.** The same step then removes the cached `abc` and makes the fake curl misbehave. An endless response (`fixture-oversized`) and a stall (`fixture-stalled`) must exit 1. After `kill -9` of a fetch, its waiter must take over (`fixture-takeover`). While a slow fetch holds the lock, one waiter must give up with instructions (`fixture-impatient`) and another must reuse the finished file (`fixture-patient`). While a fetch goes on to its second file, a waiter must already use the first (`fixture-early`). A second build of xtask with 200 ms limits runs only the two cases that must reach a limit.
- **Real downloads require** `curl` 8.4.0 or newer, network access to huggingface.co, and about 1 GB free (much more for `all`).
- **Fetch.** Run `verify.sh models`. Each pin in `models-fetch.stdout` must have a `checking` line followed by `fetched` or `ok`.
- **Idempotence.** The same step fetches again. Every result in `models-warm.stdout` must read `ok ... (already present)`.
- **Side effect.** Each run checks file sizes on disk and compares the full transcript against the selected names and sizes in `models.pins`. Extra files outside the selected set are allowed.
- **all set.** Set `SCRIBE_VERIFY_SET=all` and run `verify.sh models`.

## Gotchas

- The offline fixture runs in `all` and `pr`. It never uses the real model cache or tests network transfers.
- An existing file that fails its size check or its hash check is left in place. Delete it and re-run. A failed download does not leave a file behind. See [limits and recovery](../../../../MODELS.md#limits-and-recovery).
- The verifier resolves relative `SCRIBE_MODELS` paths from the workspace root and treats an empty value as unset.
- Set `SCRIBE_MODELS=/tmp/...` to test a cold download without touching the shared `models/` cache.
