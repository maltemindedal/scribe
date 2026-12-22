# Test models

Model files never go in the repository. `cargo xtask models fetch` downloads
them into `models/` (gitignored) from pinned Hugging Face revisions and
verifies size and SHA-256, so tests and CI are reproducible.

```sh
cargo xtask models fetch              # the ci set (default)
cargo xtask models fetch --set all    # ci plus the large reference models
```

The pins live in [`crates/xtask/models.toml`](crates/xtask/models.toml): per
model, the Hugging Face repo, file, commit revision, SHA-256, size, licence
and role. CI caches `models/` keyed on that file's hash and fetches the `ci`
set before running the ignored model tests. See the
[how-to guide](docs/guides/running-the-model-tests.md).

## Reuse downloads across worktrees

Run this in each worktree under the same user account. Choose a trusted
local cache directory outside the checkouts.

```sh
cargo xtask models fetch --cache-dir "$HOME/.cache/scribe/models"
```

Keep `models/` (or an absolute `SCRIBE_MODELS` path) separate per worktree.
The command links missing models to read-only files in the cache. Tests,
fuzzing and llama.cpp read those links as usual. Writable reference dumps
stay in the worktree's own model directory. Existing local files are checked
and left in place. Without `--cache-dir`, new downloads go directly into
the local model directory.

The cache uses a private subdirectory named by the SHA-256 of the entire
`crates/xtask/models.toml`. Both sets share it, so adding `--set all` reuses
the CI files. Concurrent fetches wait for a directory lock on a miss.
Downloads are verified before publication, and each reuse checks size and
SHA-256 again. A mismatch fails without replacing the file.

Changing the manifest selects a new cache directory. Keep old cache
directories while other worktrees still use them. If a cache file is missing,
rerunning with the same cache and manifest restores it.

## Limits and recovery

Downloads need `curl` 8.4.0 or later. Older versions ignore the size limit
when a response declares no length. `verify.sh doctor` fails below that
version. Every fetch ends, because each part of it has a limit:

| Limit | Value | Why |
|---|---|---|
| Bytes | The pinned size | A longer response cannot be the pinned file. It stops there and is not retried. |
| Attempts | 4, with pauses of 1, 2 and 4 seconds | Covers a short network failure. Each attempt starts from an empty file. |
| Inactivity | Less than 1 KiB/s for 60 seconds, or no data at all for 120 seconds | `curl` stops first and reports the reason. The second limit works without its help. |
| Total time per file | 10 minutes, plus the time the file takes at 1 Mbit/s | Includes all attempts. The largest pin (1.5 GB) gets 3.5 hours. |
| Wait for another fetch | 8 hours per file | Longer than the time limits of all pinned models together. A waiter takes a file as soon as the other fetch has published it. |
| Redirects | 5, HTTPS only | Hugging Face redirects to its download servers. |

The limits are in [`fetch.rs`](crates/xtask/src/fetch.rs).

- **A fetch failed or was interrupted.** Run the command again. An
  interrupted fetch can leave a hidden `.<file>.part`, which no other command
  reads and the next fetch of that model replaces. Valid files stay as they are.
- **"another fetch kept … locked".** A running fetch keeps the lock, however
  slow it is, and the lock ends with its process. Let it finish, or stop it
  if it hangs, then run the command again. While it downloads,
  `lsof <directory in the message>/.*.part` shows its process. There is no
  lock file to delete.
- **A local link is stale.** After the cache moved, a pin changed, or a fetch
  without `--cache-dir` finds a link to a deleted cache, the check fails and
  asks you to delete the file. In the worktree that reports the error, remove
  only the link, then fetch again:

  ```sh
  unlink models/<file>
  cargo xtask models fetch --cache-dir "$HOME/.cache/scribe/models"
  ```

  `unlink` removes the link and leaves the cached file, so other worktrees
  keep working. Do not delete or edit files in the cache to repair one worktree.

## Models

| Model | Set | Source | Licence | Size | Role and what it exercises |
|---|---|---|---|---|---|
| stories260K (F32, SPM vocab) | ci | [`ggml-org/tiny-llamas`](https://huggingface.co/ggml-org/tiny-llamas) | Not declared (see below) | 1,185,376 B | GQA head-mapping, context overflow. |
| stories15M-q8_0 | ci | [`ggml-org/tiny-llamas`](https://huggingface.co/ggml-org/tiny-llamas) | Not declared (see below) | 26,671,328 B | First quantised file. |
| SmolLM2-135M-Instruct Q8_0 | ci | [`bartowski/SmolLM2-135M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | Apache-2.0 | 144,811,360 B | First chat model. |
| Qwen3-0.6B Q8_0 | ci | [`Qwen/Qwen3-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | Apache-2.0 | 639,446,688 B | Primary acceptance model; used by the parser's ignored test `parses_qwen3_0_6b_q8_0`. |
| Qwen3-0.6B safetensors (bf16) | all | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache-2.0 | 1,503,300,328 B | Hugging Face float32 reference only. Saved as `Qwen3-0.6B-bf16.safetensors`. [`cargo xtask reference`](tools/reference/README.md) reads it. |
| Qwen2.5-0.5B-Instruct Q4_K_M | all | [`Qwen/Qwen2.5-0.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | Apache-2.0 | 491,400,032 B | Mixed-quant file for [#42](https://github.com/maltemindedal/scribe/issues/42). |

_As of 2026-10; source of truth: `crates/xtask/models.toml`, whose values come
from the Hugging Face API (`/api/models/<repo>?blobs=true`)._

### tiny-llamas licence

`ggml-org/tiny-llamas` declares no licence: its model card is the single line
"Purely for testing and fun ;)" and the API returns no `license` tag. The
files are used here only as local test fixtures and are never redistributed
from this repository.

## Changing a pin

1. Get the new commit and LFS hash from
   `https://huggingface.co/api/models/<repo>?blobs=true` (`sha` and each
   file's `lfs.sha256` and `size`).
2. Update `revision`, `sha256` and `size` in `crates/xtask/models.toml`. This
   also changes the CI cache key.
3. Delete the old file from `models/` and run `cargo xtask models fetch`.
