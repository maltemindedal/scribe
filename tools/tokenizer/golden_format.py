"""The format of the files in tests/golden/tokenizer, and their offline checks.

Everything here is standard library and works without llama.cpp or a model.
docs/tokenizer.md describes the files.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/golden/tokenizer"
CORPUS = "corpus.jsonl"

# The models whose goldens are committed, by the stem of their GGUF file, with
# what llama.cpp says about their tokenizer.
COMMITTED = {
    "Qwen3-0.6B-Q8_0": {
        "model": "gpt2",
        "pre": "qwen2",
        "n_tokens": 151936,
        "bos_id": 151643,
        "eos_id": 151645,
        "add_bos": False,
        "add_eos": False,
    },
    "SmolLM2-135M-Instruct-Q8_0": {
        "model": "gpt2",
        "pre": "smollm",
        "n_tokens": 49152,
        "bos_id": 1,
        "eos_id": 2,
        "add_bos": False,
        "add_eos": False,
    },
}

# llama.cpp does not record the Unicode version of its character table, so it
# is pinned here for the table's exact text. docs/tokenizer.md says how the
# version was found. A new PIN with another table has to be identified again.
UNICODE = {
    "unicode_version": "15.1.0",
    "unicode_table": "src/unicode-data.cpp",
    "unicode_table_sha256": "95170cd1c105a5b41a1b2dce73b0fae8ce8011ef7897600828bb2babe8b26e5d",
}

MIN_LINES = 500
CATEGORIES = (
    "ascii-prose",
    "code",
    "whitespace",
    "edge-whitespace",
    "digits",
    "swedish",
    "german",
    "swedish-law",
    "cjk",
    "emoji",
    "combining",
    "unassigned",
    "control",
    "special-tokens",
    "long",
    "other-scripts",
    "punctuation",
)

# (add_special, parse_special), in the order in which each text is recorded.
FLAGS = ((False, False), (False, True), (True, False), (True, True))

# Each code point replaces both {}. The letters show whether it joins a word,
# the two spaces whether it is whitespace, and 's whether it is punctuation.
CONTEXT = "x{}y  {}'s"
BLOCK_SIZE = 256

# (text, parse_special) -> ids, from issue #13. add_special is false.
KNOWN = {
    "Qwen3-0.6B-Q8_0": {
        ("Hello, world!", False): [9707, 11, 1879, 0],
        ("1234567890", False): [16, 17, 18, 19, 20, 21, 22, 23, 24, 15],
        ("<|im_start|>", True): [151644],
        ("<|im_start|>", False): [27, 91, 318, 4906, 91, 29],
    }
}


class GoldenError(Exception):
    pass


# --- Text -------------------------------------------------------------------

# Characters written as themselves. All others are escaped, so no editor, diff
# or checkout can drop, normalise or hide them. The ranges are fixed because a
# rule based on Python's Unicode tables would change with the Python version.
_RAW = re.compile(
    "[\x20-\x7e\u00a1-\u00ac\u00ae-\u017f\u3041-\u3096\u30a1-\u30fe\u4e00-\u9fff\uac00-\ud7a3]"
)


def encode_text(text: str) -> str:
    """`text` as a JSON string literal, in the one spelling the files use."""
    out = []
    for char in text:
        escaped = json.dumps(char)[1:-1]
        out.append(char if _RAW.match(char) and char not in '"\\' else escaped)
    return '"' + "".join(out) + '"'


def corpus_line(category: str, text: str) -> str:
    return f'{{"category": "{category}", "text": {encode_text(text)}}}'


def golden_line(text: str, ids: list[int], add_special: bool, parse_special: bool) -> str:
    flags = f'"add_special": {json.dumps(add_special)}, "parse_special": {json.dumps(parse_special)}'
    return f'{{"text": {encode_text(text)}, "ids": {json.dumps(ids)}, {flags}}}'


def _lines(data: bytes) -> list[str]:
    """The lines of a file. Only LF ends a line, and the last line needs one."""
    if not data.endswith(b"\n"):
        raise GoldenError("the last line has no LF")
    return data.decode("utf-8")[:-1].split("\n")


def read_corpus(path: Path) -> list[tuple[str, str]]:
    """The (category, text) pairs of a corpus file, or GoldenError with every bad line."""
    entries: list[tuple[str, str]] = []
    problems = []
    seen: dict[str, int] = {}
    for number, line in enumerate(_lines(path.read_bytes()), 1):
        where = f"{path.name}:{number}:"
        try:
            entry = json.loads(line)
            category, text = entry["category"], entry["text"]
            text.encode("utf-8")
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            problems.append(f"{where} not a corpus entry ({error})")
            continue
        if category not in CATEGORIES:
            problems.append(f"{where} unknown category {category!r}")
        elif line != corpus_line(category, text):
            problems.append(f"{where} write this line as {corpus_line(category, text)}")
        if text in seen:
            problems.append(f"{where} same text as line {seen[text]}")
        seen.setdefault(text, number)
        entries.append((category, text))
    if len(entries) < MIN_LINES:
        problems.append(f"{path.name}: {len(entries)} lines, at least {MIN_LINES} are required")
    present = {category for category, _ in entries}
    problems += [f"{path.name}: no line of category {c}" for c in CATEGORIES if c not in present]
    if problems:
        raise GoldenError("\n".join(problems))
    return entries


# --- Sweep ------------------------------------------------------------------


def sweep_blocks() -> list[range]:
    """The code points of planes 0 to 3 without the surrogates, in blocks."""
    starts = (*range(0, 0xD800, BLOCK_SIZE), *range(0xE000, 0x40000, BLOCK_SIZE))
    return [range(start, start + BLOCK_SIZE) for start in starts]


def in_context(char: str) -> str:
    return CONTEXT.replace("{}", char)


def fnv1a64(data: bytes) -> int:
    digest = 0xCBF29CE484222325
    for byte in data:
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return digest


def hash_ids(results: list[list[int]]) -> str:
    """FNV-1a 64 of each result as a u32 count and u32 ids, little-endian."""
    data = b"".join(struct.pack(f"<{len(ids) + 1}I", len(ids), *ids) for ids in results)
    return f"{fnv1a64(data):016x}"


def sweep_line(block: range, alone: list[list[int]], context: list[list[int]]) -> str:
    return f"{block.start:05X} {hash_ids(alone)} {hash_ids(context)}"


# --- Metadata ---------------------------------------------------------------


def build_meta(stem: str, model: dict, tokenizer: dict, hashes: dict[str, str]) -> dict:
    """The content of <stem>.meta.json. `model` is the entry in models.toml."""

    def named(flags: tuple[bool, bool]) -> dict[str, bool]:
        return dict(zip(("add_special", "parse_special"), flags))

    return {
        "oracle": {"name": "llama.cpp", **pinned_oracle(), **UNICODE},
        "model": {
            "file": model["dest"],
            **{key: model[key] for key in ("repo", "revision", "sha256", "license")},
        },
        "tokenizer": tokenizer,
        "goldens": {"flags": [named(flags) for flags in FLAGS]},
        "sweep": {
            "flags": named((False, False)),
            "context": CONTEXT,
            "block_size": BLOCK_SIZE,
            "hash": "fnv1a64",
        },
        "sha256": hashes,
    }


def render_meta(meta: dict) -> str:
    return json.dumps(meta, indent=2, ensure_ascii=True) + "\n"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned_oracle() -> dict[str, str]:
    """The tag and commit in tools/llama.cpp/PIN."""
    text = (ROOT / "tools/llama.cpp/PIN").read_text(encoding="utf-8")
    return dict(re.findall(r"^(tag|commit)=(\S+)$", text, re.MULTILINE))


def pinned_models() -> dict[str, dict[str, str]]:
    """The string values of crates/xtask/models.toml, by file stem.

    Not tomllib, which needs Python 3.11: this also runs in `cargo test`.
    """
    text = (ROOT / "crates/xtask/models.toml").read_text(encoding="utf-8")
    tables = [
        dict(re.findall(r'^(\w+) = "([^"\n]*)"$', table, re.MULTILINE))
        for table in text.split("[[model]]")[1:]
    ]
    return {table["dest"].rsplit(".", 1)[0]: table for table in tables}


def may_commit(model: dict[str, str]) -> bool:
    """False for a model without a declared licence (#91)."""
    return model["license"] != "not declared"


# --- Validation -------------------------------------------------------------


def validate(directory: Path = GOLDEN) -> list[str]:
    """Every problem in the committed files that shows without llama.cpp.

    This proves that the files are complete, consistent and the ones that were
    generated together. It cannot prove that llama.cpp gives these ids.
    """
    problems = []
    models = pinned_models()
    stems = {path.name[: -len(".meta.json")] for path in directory.glob("*.meta.json")}
    stems |= set(COMMITTED)
    known_names = {CORPUS, ".gitattributes"}
    for stem in stems:
        known_names |= {f"{stem}.jsonl", f"{stem}.sweep.txt", f"{stem}.meta.json"}
    for path in sorted(directory.iterdir()):
        if path.name not in known_names:
            problems.append(f"{path.name}: not one of the golden files")

    corpus = None
    try:
        corpus = read_corpus(directory / CORPUS)
    except (GoldenError, OSError, UnicodeDecodeError) as error:
        problems.append(str(error))

    for stem in sorted(stems):
        model = models.get(stem)
        if model is None:
            problems.append(f"{stem}: not in crates/xtask/models.toml")
        elif not may_commit(model):
            problems.append(f"{stem}: its model declares no licence, so do not commit this (#91)")
        elif stem not in COMMITTED:
            problems.append(f"{stem}: not in COMMITTED in golden_format.py")
        else:
            problems += _validate_model(directory, stem, model, corpus)
    return problems


def _validate_model(directory: Path, stem: str, model: dict, corpus: list | None) -> list[str]:
    meta_name = f"{stem}.meta.json"
    if not (directory / meta_name).is_file():
        return [f"{meta_name}: missing"]
    problems = []
    try:
        text = (directory / meta_name).read_text(encoding="utf-8")
        meta = json.loads(text)
        names = (CORPUS, f"{stem}.jsonl", f"{stem}.sweep.txt")
        hashes = {name: sha256((directory / name).read_bytes()) for name in names}
        expected = build_meta(stem, model, COMMITTED[stem], hashes)
        for name, digest in expected.pop("sha256").items():
            if meta["sha256"][name] != digest:
                problems.append(f"{name}: SHA-256 is not the one in {meta_name}")
        for group, fields in expected.items():
            for key, value in fields.items():
                if meta[group][key] != value:
                    problems.append(f"{meta_name}: {group}.{key} must be {json.dumps(value)}")
        if not problems and text != render_meta(build_meta(stem, model, COMMITTED[stem], hashes)):
            problems.append(f"{meta_name}: not in the form the generator writes")
        n_tokens = COMMITTED[stem]["n_tokens"]
        if corpus is not None:
            problems += _validate_goldens(directory / f"{stem}.jsonl", stem, corpus, n_tokens)
        problems += _validate_sweep(directory / f"{stem}.sweep.txt")
    except (GoldenError, OSError, ValueError, KeyError, TypeError) as error:
        problems.append(f"{stem}: {type(error).__name__}: {error}")
    return problems


def _validate_goldens(path: Path, stem: str, corpus: list, n_tokens: int) -> list[str]:
    lines = _lines(path.read_bytes())
    wanted = [(text, *flags) for _, text in corpus for flags in FLAGS]
    if len(lines) != len(wanted):
        return [f"{path.name}: {len(lines)} lines, the corpus needs {len(wanted)}"]
    problems = []
    found = {}
    for number, (line, (text, add_special, parse_special)) in enumerate(zip(lines, wanted), 1):
        where = f"{path.name}:{number}:"
        ids = json.loads(line).get("ids")
        if not isinstance(ids, list) or not all(type(i) is int for i in ids):
            problems.append(f"{where} ids is not a list of integers")
            continue
        if line != golden_line(text, ids, add_special, parse_special):
            problems.append(f"{where} the text or flags are not those of the corpus")
        outside = [i for i in ids if not 0 <= i < n_tokens]
        if outside:
            problems.append(f"{where} ids outside the vocabulary: {outside}")
        if not add_special:
            found[text, parse_special] = ids
    for (text, parse_special), ids in KNOWN.get(stem, {}).items():
        if found.get((text, parse_special)) != ids:
            problems.append(f"{path.name}: {text!r}, parse_special={parse_special}, must give {ids}")
    return problems


def _validate_sweep(path: Path) -> list[str]:
    lines = _lines(path.read_bytes())
    blocks = sweep_blocks()
    if len(lines) != len(blocks):
        return [f"{path.name}: {len(lines)} blocks, not {len(blocks)}"]
    return [
        f"{path.name}:{number}: not a line for block {block.start:05X}"
        for number, (line, block) in enumerate(zip(lines, blocks), 1)
        if not re.fullmatch(f"{block.start:05X} [0-9a-f]{{16}} [0-9a-f]{{16}}", line)
    ]
