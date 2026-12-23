# 0007: Read a header without mapping it, within limits

- **Status:** Accepted, built in
  [issue #87](https://github.com/maltemindedal/scribe/issues/87). Supplements
  [ADR 0004](0004-mapfile-and-safe-open.md) and
  [ADR 0005](0005-owned-weight-storage.md). The mapping's file contract now
  applies only to `GgufFile::map`.
- **Source:** issue #87.

## Context

Three things about the parser were left to its callers:

- `Gguf::tensor_bytes` took the file's bytes as an argument. A caller could pass
  those of another file and get a view of the wrong weights.
- `GgufHeader` mapped the file, so `scribe info` was under the mapping's file
  contract, though it only prints a header.
- The parser checked each count against the length of the file and against
  nothing else. A large valid file could take memory and time in proportion to
  its length. Looking up 30,076 tensors by name took 3.4 s, from a file of 1.1 MB.

## Decision

- A `Gguf` keeps the slice it was parsed from, and its tensor methods take no
  bytes. One that came from a header alone describes the tensors, and those
  methods return `HeaderOnly`. It is the same type in both cases, because
  `scribe info`, the header card, the model config and the tokenizer read only
  the header, and accept either.
- `GgufHeader` reads the header into owned memory. It takes the length and the
  bytes from one open handle.
- There is one parser. It asks an internal source for bytes and records ranges,
  which become views when all the bytes are there. A second parser for files
  would have had its own rules. Parsing longer and longer prefixes until one is
  complete would have repeated the work, and would need to tell a short prefix
  from a short file.
- The reader never asks for a byte that a valid header does not have. The parser
  knows how many bytes the items still to come take at least, and the source
  reads ahead only that far.
- The [limits](../../reference/gguf-parser.md#limits) are separate from the
  validation rules, with an error kind of their own. Those rules follow
  llama.cpp, and a file over a limit can be valid. A count that the file is too
  short for is reported as that first.
- The defaults are more than six times what the pinned files need, and are the
  same for every way to open a file. A mapping gets them too, because its header
  is parsed in the same way.
- An index of names replaces the linear search.

## Consequences

- `scribe info` has no file contract. A file that changes under it gives an
  error or an old header, never undefined behaviour.
- Reading a header copies it. For the pinned Qwen3-0.6B-Q8_0, opening and
  checking its 6 MB header went from about 4.4 ms to 5.2 ms on an Apple M5 Pro.
  That is a record, not a target ([ADR 0002](0002-correctness-only-ci.md)).
- Callers of the three tensor methods change. The
  [reference](../../reference/gguf-parser.md#changing-a-caller) lists what else
  does.
- `scribe` has no option to raise a limit. A file that needs one is an error that
  names the limit.
- The limits do not count what a caller builds from the header, such as a
  vocabulary. `max_work` bounds the number of its entries.
- The bytes still come from the caller for `Gguf::parse`. The type system ties the
  views to that slice, not to a file on disk.
