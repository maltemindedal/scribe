#!/usr/bin/env python3
"""Run the generated Qwen3 test model in Hugging Face transformers.

    python3 tiny_dump.py scribe-tiny-qwen3-f32.gguf OUT_DIR IDS.txt...

Writes OUT_DIR/<number of ids>/ as hf_dump.py does, with only the tensors that
the tests of crates/model use. gguf-py reads the weights and gives the name of
each tensor in the checkpoint. README.md says when to run this.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_format import read_ids, require_pins  # noqa: E402

require_pins(["gguf"])

import hf_dump  # noqa: E402  (it checks the other packages, then imports them)
import torch  # noqa: E402
from gguf import MODEL_ARCH, MODEL_TENSOR, TENSOR_NAMES, GGUFReader  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

KEEP = ("Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "kqv_out", "l_out", "result_norm", "logits")

# The names in the checkpoint of `transformers`. MODEL_TENSOR gives those in the GGUF.
THEIRS = {
    MODEL_TENSOR.TOKEN_EMBD: "model.embed_tokens",
    MODEL_TENSOR.OUTPUT_NORM: "model.norm",
    MODEL_TENSOR.ATTN_NORM: "model.layers.{bid}.input_layernorm",
    MODEL_TENSOR.ATTN_Q: "model.layers.{bid}.self_attn.q_proj",
    MODEL_TENSOR.ATTN_K: "model.layers.{bid}.self_attn.k_proj",
    MODEL_TENSOR.ATTN_V: "model.layers.{bid}.self_attn.v_proj",
    MODEL_TENSOR.ATTN_OUT: "model.layers.{bid}.self_attn.o_proj",
    MODEL_TENSOR.ATTN_Q_NORM: "model.layers.{bid}.self_attn.q_norm",
    MODEL_TENSOR.ATTN_K_NORM: "model.layers.{bid}.self_attn.k_norm",
    MODEL_TENSOR.FFN_NORM: "model.layers.{bid}.post_attention_layernorm",
    MODEL_TENSOR.FFN_GATE: "model.layers.{bid}.mlp.gate_proj",
    MODEL_TENSOR.FFN_UP: "model.layers.{bid}.mlp.up_proj",
    MODEL_TENSOR.FFN_DOWN: "model.layers.{bid}.mlp.down_proj",
}


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: tiny_dump.py MODEL.gguf OUT_DIR IDS.txt...")
    gguf, out_dir, *id_files = sys.argv[1:]
    reader = GGUFReader(gguf)

    def value(key):
        return reader.get_field(key).contents()

    if value("general.architecture") != MODEL_ARCH.QWEN3.name.lower():
        sys.exit(f"error: {gguf} is not a qwen3 model")
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "attention_bias": False,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "use_sliding_window": False,
        "num_hidden_layers": value("qwen3.block_count"),
        "max_position_embeddings": value("qwen3.context_length"),
        "hidden_size": value("qwen3.embedding_length"),
        "intermediate_size": value("qwen3.feed_forward_length"),
        "num_attention_heads": value("qwen3.attention.head_count"),
        "num_key_value_heads": value("qwen3.attention.head_count_kv"),
        "head_dim": value("qwen3.attention.key_length"),
        "rms_norm_eps": value("qwen3.attention.layer_norm_rms_epsilon"),
        "rope_theta": value("qwen3.rope.freq_base"),
        "vocab_size": value("qwen3.vocab_size"),
    }
    names = {
        f"{TENSOR_NAMES[tensor].format(bid=i)}.weight": f"{name.format(bid=i)}.weight"
        for tensor, name in THEIRS.items() for i in range(config["num_hidden_layers"])
    }
    # gguf-py turns the list of dimensions around, so the shapes are PyTorch's.
    weights = {names[t.name]: torch.from_numpy(t.data.copy()) for t in reader.tensors}

    hf_dump.set_up()
    with tempfile.TemporaryDirectory() as scratch:
        checkpoint, config_file = Path(scratch, "tiny.safetensors"), Path(scratch, "tiny.json")
        save_file(weights, checkpoint, metadata={"format": "pt"})
        config_file.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        model = hf_dump.load(checkpoint, config_file)
        info = dict(hf_dump.evidence(model, checkpoint, config_file))
    # The GGUF is what both sides read. The checkpoint is only a copy of it.
    info |= {"model": Path(gguf).name, "model_sha256": hf_dump.sha256(gguf)}
    runs = [read_ids(path, config["vocab_size"]) for path in id_files]
    hf_dump.dump(model, config, info.items(), out_dir, runs, keep=lambda name: name.split("-")[0] in KEEP)


if __name__ == "__main__":
    main()
