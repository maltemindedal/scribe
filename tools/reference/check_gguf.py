#!/usr/bin/env python3
"""Check the F32 GGUF from export_gguf.py against the checkpoint, bit by bit.

    python3 check_gguf.py CHECKPOINT.safetensors config.json MODEL.gguf

It shares no code with the export: `safetensors` reads the checkpoint, torch
widens it, and gguf-py reads the GGUF and gives the name of each tensor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_format import require_pins  # noqa: E402

require_pins(["gguf", "numpy", "safetensors", "torch"])

import numpy as np  # noqa: E402
import torch  # noqa: E402
from gguf import MODEL_ARCH, GGMLQuantizationType, GGUFReader, get_tensor_name_map  # noqa: E402
from safetensors import safe_open  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: check_gguf.py CHECKPOINT.safetensors config.json MODEL.gguf")
    checkpoint, config_file, gguf = sys.argv[1:]
    config = json.loads(Path(config_file).read_text())
    reader = GGUFReader(gguf)

    for key, want in {
        "general.architecture": config["model_type"],
        "general.file_type": 0,
        "tokenizer.ggml.model": "no_vocab",
        "qwen3.block_count": config["num_hidden_layers"],
        "qwen3.context_length": config["max_position_embeddings"],
        "qwen3.embedding_length": config["hidden_size"],
        "qwen3.feed_forward_length": config["intermediate_size"],
        "qwen3.attention.head_count": config["num_attention_heads"],
        "qwen3.attention.head_count_kv": config["num_key_value_heads"],
        "qwen3.attention.key_length": config["head_dim"],
        "qwen3.attention.value_length": config["head_dim"],
        "qwen3.attention.layer_norm_rms_epsilon": np.float32(config["rms_norm_eps"]),
        "qwen3.rope.freq_base": np.float32(config["rope_theta"]),
        "qwen3.vocab_size": config["vocab_size"],
    }.items():
        field = reader.get_field(key)
        if field is None or field.contents() != want:
            sys.exit(f"error: {key} is {field and field.contents()!r}, not {want!r}")

    names = get_tensor_name_map(MODEL_ARCH.QWEN3, config["num_hidden_layers"])
    tensors = {t.name: t for t in reader.tensors}
    checked, values = set(), 0
    with safe_open(checkpoint, framework="pt") as source:
        for theirs in source.keys():
            ours = names.get_name(theirs, try_suffixes=(".weight",))
            # The config ties the head to the embedding, so the GGUF leaves it out.
            if ours == "output.weight":
                ours = "token_embd.weight"
            found = tensors.get(ours)
            checked.add(ours)
            if found is None:
                sys.exit(f"error: the GGUF has no {ours} for {theirs}")
            want = source.get_tensor(theirs).to(torch.float32).numpy()
            if found.tensor_type != GGMLQuantizationType.F32 or found.data.shape != want.shape:
                sys.exit(f"error: {ours} is {found.tensor_type} {found.data.shape}, not F32 {want.shape}")
            if not np.array_equal(found.data.view(np.uint32), want.view(np.uint32)):
                sys.exit(f"error: {ours} has other values than {theirs}")
            values += want.size
    if tensors.keys() != checked:
        sys.exit(f"error: the checkpoint has no tensor for {min(tensors.keys() - checked)}")
    print(f"{gguf}: {len(reader.tensors)} tensors, {values} checkpoint values, all bit-identical")


if __name__ == "__main__":
    main()
