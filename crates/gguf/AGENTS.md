# `gguf`

These rules add to the [root `AGENTS.md`](../../AGENTS.md).

- Treat every input as hostile. A count or length from a file must not size an
  allocation: use `capped_vec` and `capped_set`. Check it against its
  [limit](../../docs/reference/gguf-parser.md#limits) before you read an item.
- For a new validation rule, add a test in the style of `tests/strictness.rs`: a
  valid file changed in exactly one place. Confirm that it goes red with the
  rule disabled.
