#!/usr/bin/env python3
"""Compare the committed Qwen3 goldens with tools/tokenizer_oracle.py.

    python3 tools/tokenizer/diagnose.py
    python3 tools/tokenizer/diagnose.py --python-unicode   # must report differences

The port was written from the same algorithm but shares no code with
llama.cpp, so agreement shows that the goldens are not an accident of the
batch helper. It covers only the qwen2 preset: the port has no smollm
pre-tokenizer, and its SentencePiece class was never tested with a dummy
prefix. By default the port uses llama.cpp's character table. Python's own
table may be of another Unicode version, and then the sweep has to differ.
Needs llama.cpp's source from tools/llama.cpp/build.sh and the Qwen3 model.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys

sys.dont_write_bytecode = True

import golden_format as fmt  # noqa: E402
from gen_golden import LLAMA, check_unicode_table, verified_model  # noqa: E402

sys.path.insert(0, str(fmt.ROOT / "tools"))

import check_oracle  # noqa: E402
import tokenizer_oracle  # noqa: E402

STEM = "Qwen3-0.6B-Q8_0"
CONTROL = 3
# Stored as a normal token, but llama.cpp's loader turns every token with a
# text it knows as an end of generation into a control token. The port takes
# the types as given. Without this, three lines with </s> differ.
MADE_CONTROL = "</s>"
FLAG_NAMES = {0x01: "C", 0x02: "N", 0x04: "L", 0x08: "Z", 0x10: "M", 0x20: "P", 0x40: "S", 0x80: "C"}


def llama_category():
    """The port's `cat0`, from llama.cpp's table. Unassigned is a kind of C."""
    table = (LLAMA / "src" / fmt.UNICODE["unicode_table"]).read_bytes()
    check_unicode_table(table)
    body = table.decode("utf-8").split("unicode_ranges_flags = {", 1)[1].split("};", 1)[0]
    ranges = re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", body)
    starts = [int(start, 16) for start, _ in ranges]
    names = [FLAG_NAMES.get(int(flags, 16), "?") for _, flags in ranges]
    return lambda char: names[bisect.bisect_right(starts, ord(char)) - 1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--python-unicode", action="store_true", help="use Python's own table")
    args = parser.parse_args()
    if not args.python_unicode:
        tokenizer_oracle.cat0 = llama_category()

    path, _ = verified_model(STEM)
    kv = check_oracle.load_kv(path)
    tokens, types, merges = (kv[f"tokenizer.ggml.{k}"] for k in ("tokens", "token_type", "merges"))
    types[tokens.index(MADE_CONTROL)] = CONTROL
    port = tokenizer_oracle.Bpe(tokens, types, merges, *check_oracle.PRESETS["qwen2"])

    records = [json.loads(line) for line in (fmt.GOLDEN / f"{STEM}.jsonl").open(encoding="utf-8")]
    records = [record for record in records if not record["add_special"]]
    bad = [r for r in records if port.encode(r["text"], r["parse_special"]) != r["ids"]]
    print(f"goldens: {len(records) - len(bad)} of {len(records)} match")
    for record in bad[:5]:
        print(f"  {fmt.encode_text(record['text'])[:80]}, parse_special={record['parse_special']}")

    lines = (fmt.GOLDEN / f"{STEM}.sweep.txt").read_text(encoding="utf-8").splitlines()
    blocks = fmt.sweep_blocks()
    wrong = []
    for block, line in zip(blocks, lines):
        chars = [chr(cp) for cp in block]
        alone = [port.encode(char, False) for char in chars]
        context = [port.encode(fmt.in_context(char), False) for char in chars]
        if fmt.sweep_line(block, alone, context) != line:
            wrong.append(f"{block.start:05X}")
    print(f"sweep: {len(blocks) - len(wrong)} of {len(blocks)} blocks match")
    if wrong:
        print(f"  different: {' '.join(wrong[:20])}")
    return 1 if bad or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
