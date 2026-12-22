#!/usr/bin/env python3
"""Generate the tokenizer goldens with llama.cpp at tools/llama.cpp/PIN.

    python3 tools/tokenizer/gen_golden.py            # write the files
    python3 tools/tokenizer/gen_golden.py --check    # compare, write nothing
    python3 tools/tokenizer/gen_golden.py --block 1F300 Qwen3-0.6B-Q8_0

Needs git, cmake, a C++17 compiler and the models of `cargo xtask models
fetch`, and no Python package. A model whose licence is not declared gets its
files in $SCRIBE_MODELS/reference/tokenizer, which git ignores (#91).
docs/tokenizer.md describes the files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import golden_format as fmt  # noqa: E402
from golden_format import GoldenError  # noqa: E402

LLAMA = fmt.ROOT / "tools/llama.cpp"
MODELS = Path(os.environ.get("SCRIBE_MODELS") or fmt.ROOT / "models")
DEFAULT = (*fmt.COMMITTED, "stories15M-q8_0")


def request(text: str, add_special: bool, parse_special: bool) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<BI", add_special | parse_special << 1, len(data)) + data


def parse_reply(reply: bytes, count: int) -> tuple[dict[str, str], list[list[int]]]:
    """The vocabulary's properties and the ids for each of `count` requests."""
    header, _, body = reply.partition(b"\n\n")
    info = dict(line.split("=", 1) for line in header.decode("utf-8").split("\n"))
    results = []
    at = 0
    try:
        for _ in range(count):
            (size,) = struct.unpack_from("<I", body, at)
            results.append(list(struct.unpack_from(f"<{size}I", body, at + 4)))
            at += 4 + 4 * size
    except struct.error:
        raise GoldenError(f"scribe-tokenize answered {len(results)} of {count} requests") from None
    if at != len(body):
        raise GoldenError("scribe-tokenize wrote more than it was asked for")
    return info, results


def check_unicode_table(table: bytes) -> None:
    if fmt.sha256(table) != fmt.UNICODE["unicode_table_sha256"]:
        raise GoldenError(f"{fmt.UNICODE['unicode_table']} is not the table of known Unicode version")


def build() -> None:
    """Build the pinned llama.cpp and require its source to be unchanged."""
    subprocess.run([LLAMA / "build.sh"], check=True, stdout=sys.stderr)
    changed = subprocess.run(
        ["git", "-C", LLAMA / "src", "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if changed:
        raise GoldenError(f"tools/llama.cpp/src is modified:\n{changed}")
    check_unicode_table((LLAMA / "src" / fmt.UNICODE["unicode_table"]).read_bytes())


def verified_model(stem: str) -> tuple[Path, dict[str, str]]:
    pin = fmt.pinned_models().get(stem)
    if pin is None:
        raise GoldenError(f"{stem}: not in crates/xtask/models.toml")
    path = MODELS / pin["dest"]
    if not path.is_file():
        raise GoldenError(f"{path} is missing; run cargo xtask models fetch")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != pin["sha256"]:
        raise GoldenError(f"{path} is not the file pinned in crates/xtask/models.toml")
    return path, pin


def tokenize(path: Path, requests: list[tuple[str, bool, bool]]) -> tuple[dict, list[list[int]]]:
    run = subprocess.run(
        [LLAMA / "build/bin/scribe-tokenize", path],
        input=b"".join(request(*r) for r in requests),
        capture_output=True,
    )
    if run.returncode != 0:
        raise GoldenError(run.stderr.decode("utf-8", "replace"))
    return parse_reply(run.stdout, len(requests))


def llama_tokenize(path: Path, text: str, *flags: str) -> list[int]:
    """The ids from llama.cpp's own command, which loads the vocabulary each time."""
    with tempfile.NamedTemporaryFile() as file:
        file.write(text.encode("utf-8"))
        file.flush()
        run = subprocess.run(
            [LLAMA / "build/bin/llama-tokenize", "-m", path, "-f", file.name]
            + ["--ids", "--no-escape", "--log-disable", *flags],
            capture_output=True,
        )
    if run.returncode != 0:
        raise GoldenError(run.stderr.decode("utf-8", "replace"))
    return json.loads(run.stdout)


def check_sequences(stem: str, directory: Path, whole: list[int]) -> list[str]:
    """Require each committed <stem>-<n>.txt to hold the first n ids of text.txt."""
    files = sorted(directory.glob(f"{stem}-*.txt"))
    for file in files:
        count = int(file.stem.rsplit("-", 1)[1])
        ids = [int(i) for i in file.read_text(encoding="utf-8").split()]
        if len(ids) != count or ids != whole[:count]:
            raise GoldenError(f"{file.name} is not the first {count} ids of text.txt")
    return [file.name for file in files]


def joined_corpus(corpus: list[tuple[str, str]]) -> str:
    """The decoded texts as one. The file itself has escapes for the difficult characters."""
    return "\n".join(text for _, text in corpus)


def direct_checks(stem: str, path: Path) -> None:
    """Compare scribe-tokenize with llama-tokenize, and both with committed ids."""
    prose = (LLAMA / "text.txt").read_text(encoding="utf-8")
    corpus = joined_corpus(fmt.read_corpus(fmt.GOLDEN / fmt.CORPUS))
    known = fmt.KNOWN.get(stem, {})
    cases = [(text, parse) for text in (prose, corpus) for parse in (False, True)] + list(known)
    _, batch = tokenize(path, [(text, False, parse) for text, parse in cases])
    for (text, parse), ids in zip(cases, batch):
        flags = ["--no-bos"] + ([] if parse else ["--no-parse-special"])
        if llama_tokenize(path, text, *flags) != ids:
            raise GoldenError(f"{stem}: llama-tokenize and scribe-tokenize differ on {text!r:.60}")
        if known.get((text, parse), ids) != ids:
            raise GoldenError(f"{stem}: {text!r}, parse_special={parse}, gives {ids}")

    whole = llama_tokenize(path, prose)
    names = ", ".join(check_sequences(stem, LLAMA / "tokens", whole)) or "none committed"
    print(f"{stem}: llama-tokenize agrees on {len(cases)} texts; token sequences: {names}")


def generate(stem: str, path: Path, pin: dict[str, str]) -> dict[str, bytes]:
    """The files for one model, by name."""
    corpus_bytes = (fmt.GOLDEN / fmt.CORPUS).read_bytes()
    corpus = fmt.read_corpus(fmt.GOLDEN / fmt.CORPUS)
    records = [(text, *flags) for _, text in corpus for flags in fmt.FLAGS]
    blocks = fmt.sweep_blocks()
    chars = [chr(cp) for block in blocks for cp in block]
    sweep = [(c, False, False) for c in chars] + [(fmt.in_context(c), False, False) for c in chars]
    info, results = tokenize(path, records + sweep)

    goldens = [
        fmt.golden_line(text, ids, add_special, parse_special)
        for (text, add_special, parse_special), ids in zip(records, results)
    ]
    alone = results[len(records) : len(records) + len(chars)]
    context = results[len(records) + len(chars) :]
    size = fmt.BLOCK_SIZE
    lines = [
        fmt.sweep_line(block, alone[i * size : (i + 1) * size], context[i * size : (i + 1) * size])
        for i, block in enumerate(blocks)
    ]
    files = {
        f"{stem}.jsonl": ("\n".join(goldens) + "\n").encode("utf-8"),
        f"{stem}.sweep.txt": ("\n".join(lines) + "\n").encode("utf-8"),
    }
    ids = {key: int(info[key]) for key in ("bos_id", "eos_id")}
    tokenizer = {
        "model": info["model"],
        "pre": info["pre"] or None,
        "n_tokens": int(info["n_tokens"]),
        **{key: value if value >= 0 else None for key, value in ids.items()},
        **{key: info[key] == "1" for key in ("add_bos", "add_eos")},
    }
    hashes = {fmt.CORPUS: fmt.sha256(corpus_bytes)}
    hashes.update((name, fmt.sha256(data)) for name, data in files.items())
    meta = fmt.build_meta(stem, pin, tokenizer, hashes)
    files[f"{stem}.meta.json"] = fmt.render_meta(meta).encode("utf-8")
    return files


def compare(directory: Path, fresh: dict[str, bytes]) -> list[str]:
    """Where the files in `directory` differ from `fresh`, one line per file."""
    problems = []
    for name, data in fresh.items():
        path = directory / name
        if not path.is_file():
            problems.append(f"{path}: missing")
            continue
        old = path.read_bytes()
        if old == data:
            continue
        pairs = zip(old.split(b"\n"), data.split(b"\n"))
        for number, (was, now) in enumerate(pairs, 1):
            if was != now:
                problems.append(f"{path}:{number}: has {was[:200]!r}, llama.cpp gives {now[:200]!r}")
                break
        else:
            problems.append(f"{path}: differs at the end of file")
    return problems


def print_block(path: Path, start: int) -> None:
    block = next((b for b in fmt.sweep_blocks() if start in b), None)
    if block is None:
        raise GoldenError(f"no block of planes 0 to 3 holds {start:05X}")
    chars = [chr(cp) for cp in block]
    texts = chars + [fmt.in_context(c) for c in chars]
    _, ids = tokenize(path, [(text, False, False) for text in texts])
    print(fmt.sweep_line(block, ids[: len(chars)], ids[len(chars) :]))
    for cp, alone, context in zip(block, ids, ids[len(chars) :]):
        print(f"U+{cp:04X} {alone} {context}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", nargs="*", metavar="MODEL", help=f"default: {' '.join(DEFAULT)}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with the files, write nothing")
    mode.add_argument(
        "--block",
        type=lambda text: int(text, 16),
        metavar="HEX",
        help="print the sweep's ids for the block with this code point",
    )
    args = parser.parse_args()

    build()
    problems = []
    for stem in args.models or DEFAULT:
        path, pin = verified_model(stem)
        if args.block is not None:
            print_block(path, args.block)
            continue
        direct_checks(stem, path)
        files = generate(stem, path, pin)
        directory = fmt.GOLDEN if fmt.may_commit(pin) else MODELS / "reference/tokenizer"
        if not args.check:
            directory.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (directory / name).write_bytes(data)
            print(f"{stem}: wrote {len(files)} files to {directory}")
        elif not (directory / f"{stem}.meta.json").exists() and not fmt.may_commit(pin):
            print(f"{stem}: SKIP comparison, nothing was generated locally")
        else:
            found = compare(directory, files)
            print(f"{stem}: {len(found)} of {len(files)} files differ from llama.cpp's output")
            problems += found
    if args.block is None:
        problems += fmt.validate()
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (GoldenError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")
