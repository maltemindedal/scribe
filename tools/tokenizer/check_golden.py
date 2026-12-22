#!/usr/bin/env python3
"""Check the committed tokenizer goldens without llama.cpp or a model.

    python3 tools/tokenizer/check_golden.py

Ordinary CI runs this through crates/tokenizer/tests/golden_files.rs. It
cannot tell whether llama.cpp gives the recorded ids: `gen_golden.py --check`
does that.
"""

import sys

sys.dont_write_bytecode = True

import golden_format  # noqa: E402

if __name__ == "__main__":
    found = golden_format.validate()
    for problem in found:
        print(problem, file=sys.stderr)
    print(f"tokenizer goldens: {len(found)} problem(s)")
    sys.exit(1 if found else 0)
