# Tokenizer

What the `tokenizer` crate does, and the texts and token ids that it has to
reproduce. The crate loads a byte-level BPE vocabulary, turns a text into ids
and ids into bytes. [`scribe tokenize`](reference/cli.md#tokenize) does the
first on the command line. The [test data](#files) comes from llama.cpp.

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

## Loading a vocabulary

`Tokenizer::from_gguf` follows `llama_vocab::impl::load` in
`src/llama-vocab.cpp` at the commit in [`PIN`](../tools/llama.cpp/PIN). A
missing key gets the value that llama.cpp uses, and a wrong token type is
corrected as llama.cpp corrects it. The tokenizer owns its data and does not
borrow the file.

`tokenizer.ggml.model` must be `gpt2`. `llama`, which is SentencePiece, is not
supported yet ([#18](https://github.com/maltemindedal/scribe/issues/18)).
`tokenizer.ggml.pre` must be one of these:

| `tokenizer.ggml.pre` | Preset | Adds BOS without `add_bos_token` | Whole words skip the merges |
|---|---|---|---|
| `qwen2` | `Qwen2` | no | no |
| `qwen35` | `Qwen35` | no | no |
| `llama-bpe`, `llama3`, `lfm2` | `Llama3` | yes | yes |
| `smollm` | `Smollm` | no | no |
| `gpt-2` | `Gpt2` | no | no |

No preset adds EOS by default.

### Special tokens

- **Corrected types.** Every token whose text is in the loader's list of
  end-of-generation texts becomes a control token. So does one token for each
  fill-in-the-middle role, found by its text when the file has no id for the
  role. So `</s>` in Qwen3 is one token when `parse_special` is true, although
  the file stores it as a normal token. The gpt-oss channel tokens become
  user-defined.
- **Two exceptions.** `<|end|>` becomes user-defined beside gpt-oss's
  `<|return|>` and `<|call|>`, and `</s>` becomes normal beside
  `<|tool_response>` or a `<|plamo:eos|>` that is the EOS token. Neither is then
  a stop token.
- **Stop tokens.** `Vocab::end_of_generation` has more tokens than the EOS id
  in the file. For Qwen3 it is `</s>`, `<|endoftext|>`, `<|im_end|>`,
  `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`. For SmolLM2 it is
  `<|endoftext|>`, `<|im_end|>` and `<reponame>`.
- **Cutting a text.** `Vocab::partition` cuts out the longest token first,
  everywhere in the text, and then the next one from what is left. Length is in
  bytes. Control and unknown tokens are found only with `parse_special`,
  user-defined tokens always, and unused tokens never.
- **Never sampled.** `Vocab::never_sample` lists the unused tokens that are not
  stop tokens. For Qwen3 these are the padding rows 151,669 to 151,935.
  `sampler::Sampler::new` takes the list. llama.cpp has no such rule.

### Where Scribe differs

These files load in llama.cpp and are errors in Scribe:

- A missing `tokenizer.ggml.pre`, `default`, and every name that is not in the
  table.
- A special-token id outside the vocabulary. llama.cpp warns and uses its
  default.
- `token_type` or `scores` with more elements than there are tokens.
- A merge that is not two texts with one space between them, or whose left
  part, right part or result is not a token.
- A token with a NUL byte. llama.cpp cuts the text there.
- A `general.name` or `general.architecture` that can make llama.cpp strip the
  whitespace beside special tokens, such as a name with `phi-3` in it. Scribe
  goes by the name alone.

A repeated token is an error here and stops the process in llama.cpp.

Three choices are not in the file format:

- Without a BOS or EOS id, llama.cpp takes id 11, which is Falcon's. Scribe has
  no BOS or EOS then, and a file that asks to add the missing token is an error.
- When several texts of one list are tokens, llama.cpp takes the first in the
  order of a hash map. Scribe takes the first in the list. This decides which
  of them is the end-of-turn token, and for the fill-in-the-middle tokens also
  which one is corrected and, for the pad, repository and separator tokens,
  which one is a stop token.
- Special tokens of equal length are cut out in the order of their ids.
  llama.cpp leaves this to an unstable sort.

Not read, because they change neither the ids of a BPE text nor the stop
tokens: the unknown, separator and mask ids, `add_sep_token`,
`add_space_prefix`, `remove_extra_whitespaces`, the normalizer keys and
llama.cpp's `clean_spaces` flag, which only its detokenizer uses.
`suppress_tokens`, which llama.cpp's sampler bans, is not read either.

## Splitting a text into words

BPE merges only inside a word. `pre_tokenize(preset, text)` gives the words of
one piece of ordinary text between two special tokens, in order. Together they
are the whole text. It allocates nothing, and its work is linear in the text.

A model defines its words by a regular expression. llama.cpp has hand-written
state machines for the expressions below, in `src/unicode.cpp`, and Scribe ports
those. Only the first step of `Smollm`, a single `\p{N}`, runs in a regular
expression engine there. At each position the first alternative that matches makes the word.

| Preset | Expression in llama.cpp |
|---|---|
| `Qwen2` | <code>(?:'[sS]&#124;'[tT]&#124;'[rR][eE]&#124;'[vV][eE]&#124;'[mM]&#124;'[lL][lL]&#124;'[dD])&#124;[^\r\n\p{L}\p{N}]?\p{L}+&#124;\p{N}&#124; ?[^\s\p{L}\p{N}]+[\r\n]*&#124;\s*[\r\n]+&#124;\s+(?!\S)&#124;\s+</code> |
| `Llama3` | The same with `\p{N}{1,3}` for `\p{N}`. |
| `Qwen35` | As `Qwen2`, with `[\p{L}\p{M}]+` for `\p{L}+`, and `\p{M}` in the class of other characters. |
| `Gpt2` | <code>'s&#124;'t&#124;'re&#124;'ve&#124;'m&#124;'ll&#124;'d&#124; ?\p{L}+&#124; ?\p{N}+&#124; ?[^\s\p{L}\p{N}]+&#124;\s+(?!\S)</code> |
| `Smollm` | `\p{N}`, and then the one of `Gpt2` on each part between two digits. |

- **`Smollm` has two steps.** The end of a part counts as the end of the text.
  So in `a  1` the two spaces are one word, and in `a  b` they are two.
- **`Gpt2` and `Smollm`** also make a word of a lone whitespace character that
  no alternative matches.
- **Contractions fold ASCII only.** The expressions in the models'
  `tokenizer.json`, which llama.cpp quotes, have `(?i:'s|...)`. A Unicode-aware
  engine also matches U+017F (`ſ`) as an `s` there. llama.cpp does not, and
  neither does Scribe.

### Character classes

`\p{L}`, `\p{N}`, `\p{M}` and `\s` come from llama.cpp's own table, which is
[Unicode 15.1.0](#what-the-goldens-depend-on), and not from the Rust standard
library. `char::is_alphabetic` is another set than `\p{L}`. An unassigned code
point is a plain other character, like punctuation.

[`crates/tokenizer/src/unicode_data.rs`](../crates/tokenizer/src/unicode_data.rs)
is generated from the llama.cpp source that `tools/llama.cpp/build.sh` checks
out. It names the commit and has the licence of llama.cpp. To write it again, or
to compare it:

```sh
python3 tools/tokenizer/gen_unicode.py
python3 tools/tokenizer/gen_unicode.py --check
```

### The oracle

[`oracle.rs`](../crates/tokenizer/tests/oracle.rs) runs the expressions with
`fancy-regex`, a dependency of the tests only, and requires the same words for
the corpus, for all short texts of the characters that matter, for random texts,
and for each code point of planes 0 to 3 alone and beside a letter, a digit,
whitespace, a line break and punctuation. The expressions are copied from the
source of llama.cpp. No `tokenizer.json` was read.

The two disagree in two cases. The test lists the code points and fails if they
are not exactly these. It also requires that Scribe splits at each code point of
the first case as at an unassigned one:

- **Unicode 16.0.** `fancy-regex` takes its classes from `regex-syntax`, which
  is at 16.0. That version added 4,302 letters, 80 numbers and 51 marks, such as
  U+1C89. They are unassigned in llama.cpp. The marks matter for `Qwen35` only.
- **U+017F**, with the expressions of `tokenizer.json`, as above.

## Encoding

`Tokenizer::encode(text, add_special, parse_special)` gives the ids of a text:

1. With `add_special`, the BOS token, if the file or the preset asks for one.
2. The text, [cut at special tokens](#special-tokens). `parse_special` also
   finds the control tokens. Leave it off for text from a user, who could
   otherwise end a chat turn by writing `<|im_end|>`.
3. Each piece between them, [split into words](#splitting-a-text-into-words).
   A preset whose whole words skip the merges looks up the word first.
4. Each other word as the tokens of its bytes, merged. Of all adjacent pairs
   that have a merge, the one with the lowest rank merges, and of equal ranks
   the one furthest left, until no pair is left.
5. With `add_special`, the EOS token, if the file asks for one.

- **Two BOS tokens.** `add_special` does not look whether the text has a BOS
  token already. llama.cpp keeps both too, and logs a warning. Scribe has no
  warning.
- **Bytes without a token** are left out of the ids, without an error, as in
  llama.cpp. The bytes on both sides of one do not merge.
- **Long words.** The words of a text can be as long as the text. The merge loop
  keeps the pairs in a heap, so a word of n bytes takes O(n log n) time. A word of
  1 MB needs about 50 to 100 MB while it is encoded. Each thread keeps its buffers for
  the next call, at most about 200 KB of them. A test counts the work and the
  memory for words of 1 MB.

## Decoding

`Tokenizer::decode(ids)` gives bytes, because a token can end inside a character.
An id outside the vocabulary is an `UnknownToken` error with its position.

| Token | Gives |
|---|---|
| Normal | The bytes that its text stands for in the GPT-2 byte alphabet, where `Ġ` is a space. |
| Control, unknown, user-defined | Its text, such as `<\|im_end\|>`. BOS and EOS are no exception. |
| Unused, or of an unknown type | Nothing. |
| Byte | The byte, for a text such as `<0xF0>`. Otherwise nothing. |

This is llama.cpp's `llama_detokenize` with `unparse_special` and without
`remove_special`. There is no flag to leave control tokens out yet
([#17](https://github.com/maltemindedal/scribe/issues/17)). These are the
differences, and none affects a committed model:

- For the presets `Llama3` and `Gpt2`, `llama_detokenize` afterwards removes some
  spaces, such as the one in `" !"`. Its function for a single token
  does not, and neither does Scribe.
- When the text of a normal token has a character that is not in the byte
  alphabet, llama.cpp writes `[UNK_BYTE_0x` and more in its place. Scribe gives the character
  itself. `encode` never gives such a token.
- `llama_detokenize` drops one space at the start for a file that sets
  `tokenizer.ggml.add_space_prefix` to true. Scribe does not read that key.
- A byte token whose text is not two hex digits in `<0x…>` gives nothing.
  llama.cpp reads the digits among its fourth and fifth byte, and does not load
  a file with a byte token shorter than three bytes.

### Round trip

`decode(encode(text)) == text` holds for every text and all four combinations of
the flags when three things are true of the vocabulary:

- Every byte has a token. This is true of Qwen3 and **not of SmolLM2**, which
  lacks [21 bytes](#what-the-goldens-depend-on). A text with such a byte comes
  back without it, silently, and otherwise unchanged. The same ids as llama.cpp and the
  same text are not both possible there. It concerns 8 of the 936 texts of the
  corpus: seven with control characters, and U+50000.
- `add_special` adds nothing, as for both committed models. Otherwise the result
  has the text of the BOS or EOS token too.
- The tokens of single bytes, and those that merges and whole words give, are
  normal tokens, or control, unknown or user-defined ones with a text of
  printable ASCII. This is true of both models.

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

To add a text, append a line and run the generator. A text with a byte that
SmolLM2 has no token for also raises `corpus_with_loss` in
[`goldens.rs`](../crates/tokenizer/tests/goldens.rs). A text needs one spelling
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
| `cargo test -p tokenizer --test goldens -- --ignored` | Qwen3 and the other [CI models](guides/running-the-model-tests.md) | Any id that differs from llama.cpp's, for every line and every code point of the sweep. A text that does not [come back](#round-trip) from its ids, for every line and 5,000 random texts, or that loses anything but the bytes without a token. |
| `cargo test -p tokenizer` | Nothing | A text that is split into other words than the [regular expressions](#the-oracle) give, merges in another order than the rules above on small random vocabularies, a golden file with a missing line, and work that is not linear. |
| `python3 tools/tokenizer/gen_unicode.py --check` | The llama.cpp source | A character class that differs from llama.cpp's table. |
| `python3 tools/tokenizer/diagnose.py` | The llama.cpp source and Qwen3 | A Qwen3 id that the independent Python port gives differently. |

CI runs the first, and the tests that show it can fail, as part of
`cargo test --workspace`, which also has the test of the words. It runs the test
of the goldens with the other model tests. It
has no llama.cpp. If somebody changes an id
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
- **Bytes without a token.** SmolLM2 has no token for 21 bytes: 04, 06, 13, 14,
  16, 1D, C0, C1, F1, F2 and F5 to FF. llama.cpp leaves such a byte out of the
  ids without an error, so the ids of a text with U+0004 or U+50000 do not
  decode to the same text.
- **Unused tokens.** Qwen3's `[PAD151669]` and the other padding tokens are
  never recognised in a text.
