# Tokenizer goldens

The texts and token ids that Scribe's tokenizer has to reproduce. The
tokenizer itself is not built yet
([roadmap](https://github.com/maltemindedal/scribe/issues/1)). This page
describes the test data, which comes from llama.cpp.

## Scribe follows llama.cpp

llama.cpp and Hugging Face `tokenizers` give different ids for some texts on
Qwen models. The Hugging Face tokenizer first normalises the text to NFC, so
`e` followed by U+0301 becomes `é`. llama.cpp does not normalise. Scribe
follows llama.cpp, because it reads the same GGUF files and is benchmarked
against llama.cpp.

How often they differ was counted once, in the research before this
repository existed. It found a difference on 133 of 8,028 strings for
Qwen3-0.6B, all of which change under NFC. That research used the llama.cpp
inside `llama-cpp-python` 0.3.36, whose commit is unknown, and neither its
strings nor its Hugging Face version are in this repository
([report](../research/report.md)). The data below does not repeat that count.
Hugging Face was not run for it.

## Files

Everything is in [`tests/golden/tokenizer/`](../tests/golden/tokenizer).

| File | Holds |
|---|---|
| `corpus.jsonl` | 936 texts, one JSON object per line with `category` and `text`. |
| `<model>.jsonl` | The ids of every text for all four combinations of the two flags, so four lines per text, in corpus order. |
| `<model>.sweep.txt` | One hash per block of 256 code points for every code point of planes 0 to 3. |
| `<model>.meta.json` | What made the files: the llama.cpp commit, its Unicode version, the model's SHA-256, the tokenizer preset, the flags, and the SHA-256 of the other files. |

`<model>` is the stem of the GGUF file in [`MODELS.md`](../MODELS.md).

| Model | `tokenizer.ggml.pre` | Model licence |
|---|---|---|
| `Qwen3-0.6B-Q8_0` | `qwen2` | Apache-2.0 |
| `SmolLM2-135M-Instruct-Q8_0` | `smollm` | Apache-2.0 |

A line of `<model>.jsonl` looks like this:

```json
{"text": "<|im_start|>", "ids": [27, 91, 318, 4906, 91, 29], "add_special": false, "parse_special": false}
```

- `parse_special` turns the text of a control token, such as `<|im_start|>`,
  into that token. User-defined tokens such as Qwen3's `<think>` become one
  token with either value.
- `add_special` adds the tokens that the model asks for at the start and end.
  Both committed models ask for none, although both have a BOS id, so this
  flag never changes their ids.

The files are JSON Lines so that control characters, trailing spaces and line
breaks survive git and editors. Printable ASCII, U+00A1 to U+017F without the
soft hyphen, kana, common Chinese characters and Hangul are written as
themselves. Every other character is a `\u` escape, in surrogate pairs above
U+FFFF, which also keeps an editor from normalising `e` and U+0301. A
`.gitattributes` file in the directory turns off line-ending conversion.

### Corpus

The texts were written for this project. They quote no other work and name no
real person, and the statutes in the Swedish legal texts are invented. The
categories cover prose, code, whitespace runs, digits, Swedish, German,
Swedish legal text, CJK, emoji, combining marks, unassigned code points,
control characters, special-token strings, other scripts, punctuation, and
long texts with one of about 10 KB.

To add a text, append a line and run the generator. A text needs one spelling
only, so the checker prints the line to use when an escape is missing.

### Code-point sweep

Each line of `<model>.sweep.txt` has the first code point of a block in hex
and two hashes. The first covers each code point as a text of its own. The
second covers each code point in place of both `{}` in the fixed text
`x{}y  {}'s`. There the letters show whether it joins a word, the two spaces
whether it is whitespace, and `'s` whether it is punctuation. The surrogates
U+D800 to U+DFFF are left out, which leaves 1,016 blocks. Both flags are
false.

A hash is FNV-1a 64 over the results of the block in code-point order. Each
result is its number of ids and then the ids, all as little-endian `u32`. To
see the ids behind a hash that does not match, name any code point in the
block:

```sh
python3 tools/tokenizer/gen_golden.py --block 1F323 Qwen3-0.6B-Q8_0
```

## Regenerating

```sh
cargo xtask models fetch && python3 tools/tokenizer/gen_golden.py
```

This needs `git`, `cmake`, a C++17 compiler and Python 3.9 or newer without
packages. The first run fetches and builds llama.cpp at the commit in
[`PIN`](../tools/llama.cpp/PIN), as for the
[reference dumps](../tools/llama.cpp/README.md). Later runs are offline and
take about ten seconds. The output depends only on the corpus, llama.cpp and
the models, so a second run writes the same bytes.

The generator refuses a model file or a llama.cpp checkout that is not the
pinned one. It gets the ids from `scribe-tokenize`, a small program around
llama.cpp's own tokenize function that takes many texts at once. On the whole
corpus joined into one text, on `tools/llama.cpp/text.txt` and on the known ids from
[#13](https://github.com/maltemindedal/scribe/issues/13), it compares that
program with `llama-tokenize`. It also requires the committed 1, 17 and 128
token sequences in `tools/llama.cpp/tokens/` to be the start of the ids of
`text.txt`.

### stories15M

The tiny-llamas models declare no licence, so nothing derived from them is
committed until [#91](https://github.com/maltemindedal/scribe/issues/91) is
decided. The command above also writes the stories15M-q8_0 files, to
`models/reference/tokenizer/`, which git ignores. `SCRIBE_MODELS` moves that
directory. The SentencePiece encoder of
[#18](https://github.com/maltemindedal/scribe/issues/18) can be tested against
them. For the smaller vocabulary, name the model:

```sh
python3 tools/tokenizer/gen_golden.py stories260K
```

There `add_special` does matter: both models ask for a BOS token.

## Checking

| Command | Needs | Finds |
|---|---|---|
| `python3 tools/tokenizer/check_golden.py` | Python only | A missing, incomplete or edited file, metadata that disagrees with the pins, and a changed known id. |
| `python3 tools/tokenizer/gen_golden.py --check` | The llama.cpp build and the models | Any id, hash or text that differs from what llama.cpp gives now. It writes nothing. |
| `python3 tools/tokenizer/diagnose.py` | The llama.cpp source and Qwen3 | A Qwen3 id that the independent Python port gives differently. |

Ordinary CI runs only the first, and the tests that show it can fail, as part
of `cargo test --workspace`. It has no llama.cpp. If somebody changes an id
and also updates the hash in `<model>.meta.json`, only
`gen_golden.py --check` notices.

`diagnose.py` uses [`tools/tokenizer_oracle.py`](../tools/tokenizer_oracle.py),
whose [limits](../research/README.md#tools-the-tokenizer-oracle) apply. It
covers the `qwen2` preset only.

## What the goldens depend on

- **Unicode 15.1.0.** llama.cpp has its own character table and does not say
  which version it is. The version was found by comparing the table with
  Unicode 17.0.0: the two differ on 9,988 code points of planes 0 to 3, all
  unassigned in llama.cpp's table, which is the number of characters that
  versions 16.0 and 17.0 added. The generator accepts only this table. A
  tokenizer with newer data gives other ids: with Unicode 17.0.0 the Python
  port differs on 58 of the 1,016 blocks for Qwen3.
- **Token types that llama.cpp changes.** Qwen3's file stores `</s>` (id
  128247) as a normal token. llama.cpp's loader makes it a control token,
  because it knows the text as an end of generation. So `</s>` is one token
  when `parse_special` is true.
- **Unused tokens.** Qwen3's `[PAD151669]` and the other padding tokens are
  never recognised in a text.
