#!/usr/bin/env python3
"""Write the greedy continuation of a prompt by Qwen3 in Hugging Face transformers.

    python3 hf_greedy.py CHECKPOINT.safetensors config.json PROMPT_IDS.txt OUT.txt

Runs in float32 with eager attention and without a KV cache, so each step is a
full pass over the prompt and the tokens so far, as in Scribe. README.md
describes OUT.txt, which is committed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_dump  # noqa: E402  (it checks the packages, then imports them)
import torch  # noqa: E402
from dump_format import read_ids  # noqa: E402

STEPS = 64


def main():
    if len(sys.argv) != 5:
        sys.exit("usage: hf_greedy.py CHECKPOINT.safetensors config.json PROMPT_IDS.txt OUT.txt")
    checkpoint, config_file, prompt_file, out = sys.argv[1:]
    prompt = read_ids(prompt_file, json.loads(Path(config_file).read_text())["vocab_size"])
    hf_dump.set_up()
    model = hf_dump.load(checkpoint, config_file)

    ids, steps = list(prompt), []
    for _ in range(STEPS):
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1]
        if logits.dtype != torch.float32:
            sys.exit(f"error: the logits are {logits.dtype}, not float32")
        (first, second), (token, other) = (part.tolist() for part in logits.topk(2))
        ids.append(token)
        steps.append(f"{token} {first - second:.6f} {other}\n")

    info = hf_dump.evidence(model, checkpoint, config_file)
    lines = [f"{key}={value}\n" for key, value in info]
    lines.append(f"prompt={' '.join(map(str, prompt))}\n")
    Path(out).write_text("".join(lines + steps))
    print(f"wrote {len(steps)} tokens after {len(prompt)} to {out}")


if __name__ == "__main__":
    main()
