#!/usr/bin/env python3
"""Write a Qwen3 bf16 safetensors checkpoint as an F32 GGUF with the same values.

    python3 export_gguf.py CHECKPOINT.safetensors config.json OUT.gguf

For tests only: the file has no tokenizer. It needs no package. The values are
exact, because every bf16 value is an f32 value. README.md has the name mapping
and says why no value changes its place. `check_gguf.py` checks the result with
other code.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import struct
import sys
from pathlib import Path

ALIGNMENT = 32
F32 = 0  # GGML_TYPE_F32, and also the file type LLAMA_FTYPE_ALL_F32.
CHUNK = 1 << 23
EMBEDDING, HEAD = "model.embed_tokens.weight", "lm_head.weight"

# The config values this export stands for. Any other changes what the model computes.
REQUIRED = {
    "model_type": "qwen3",
    "attention_bias": False,
    "hidden_act": "silu",
    "rope_scaling": None,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
}


def widen(bf16):
    """bf16 bytes as f32 bytes. A bf16 is the upper half of the f32 with the same value."""
    f32 = bytearray(2 * len(bf16))
    f32[2::4], f32[3::4] = bf16[0::2], bf16[1::2]
    return f32


def mapping(config):
    """GGUF name -> (checkpoint name, checkpoint shape), in the order they are written."""
    width, hidden, head = config["hidden_size"], config["intermediate_size"], config["head_dim"]
    q, kv = config["num_attention_heads"] * head, config["num_key_value_heads"] * head
    tensors = {"token_embd.weight": (EMBEDDING, [config["vocab_size"], width])}
    for i in range(config["num_hidden_layers"]):
        for ours, theirs, shape in [
            ("attn_norm", "input_layernorm", [width]),
            ("attn_q", "self_attn.q_proj", [q, width]),
            ("attn_k", "self_attn.k_proj", [kv, width]),
            ("attn_v", "self_attn.v_proj", [kv, width]),
            ("attn_output", "self_attn.o_proj", [width, q]),
            ("attn_q_norm", "self_attn.q_norm", [head]),
            ("attn_k_norm", "self_attn.k_norm", [head]),
            ("ffn_norm", "post_attention_layernorm", [width]),
            ("ffn_gate", "mlp.gate_proj", [hidden, width]),
            ("ffn_up", "mlp.up_proj", [hidden, width]),
            ("ffn_down", "mlp.down_proj", [width, hidden]),
        ]:
            tensors[f"blk.{i}.{ours}.weight"] = (f"model.layers.{i}.{theirs}.weight", shape)
    tensors["output_norm.weight"] = ("model.norm.weight", [width])
    return tensors


def metadata(config):
    """The GGUF keys that `model::ModelConfig` and llama.cpp read. A str, int (u32) or float (f32) each."""
    values = {
        "block_count": config["num_hidden_layers"],
        "context_length": config["max_position_embeddings"],
        "embedding_length": config["hidden_size"],
        "feed_forward_length": config["intermediate_size"],
        "attention.head_count": config["num_attention_heads"],
        "attention.head_count_kv": config["num_key_value_heads"],
        "attention.key_length": config["head_dim"],
        "attention.value_length": config["head_dim"],
        "attention.layer_norm_rms_epsilon": float(config["rms_norm_eps"]),
        "rope.freq_base": float(config["rope_theta"]),
        "vocab_size": config["vocab_size"],
    }
    return {
        "general.architecture": "qwen3",
        "general.file_type": F32,
        **{f"qwen3.{key}": value for key, value in values.items()},
        "tokenizer.ggml.model": "no_vocab",
    }


def string(text):
    return struct.pack("<Q", len(text.encode())) + text.encode()


def key_value(key, value):
    if isinstance(value, str):
        return string(key) + struct.pack("<I", 8) + string(value)
    if isinstance(value, float):
        return string(key) + struct.pack("<If", 6, value)
    return string(key) + struct.pack("<II", 4, value)


def element_count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def padding(size):
    return -size % ALIGNMENT


class Checkpoint:
    """The tensors of a mapped safetensors file, checked against the file's size."""

    def __init__(self, path, data):
        self.path, self.data = path, data
        size = struct.unpack_from("<Q", data)[0]
        self.start = 8 + size
        self.tensors = json.loads(data[8:self.start])
        self.tensors.pop("__metadata__", None)

    def find(self, name, shape):
        """Where the bf16 tensor `name` begins and ends in the file. It has to have `shape`."""
        info = self.tensors.get(name)
        if info is None:
            sys.exit(f"error: {self.path} has no tensor {name}")
        if info["dtype"] != "BF16" or info["shape"] != shape:
            sys.exit(f"error: {name} is {info['dtype']} {info['shape']}, not BF16 {shape}")
        begin, end = info["data_offsets"]
        if end - begin != 2 * element_count(shape):
            sys.exit(f"error: {name} has {end - begin} bytes, its shape needs {2 * element_count(shape)}")
        if self.start + end > len(self.data):
            sys.exit(f"error: {name} ends outside the file")
        return self.start + begin, self.start + end


def export(source, config_file, out):
    config = json.loads(Path(config_file).read_text())
    for key, want in REQUIRED.items():
        if config[key] != want:
            sys.exit(f"error: {config_file}: {key} is {config[key]!r}, and only {want!r} is supported")
    tensors = mapping(config)

    with open(source, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        checkpoint = Checkpoint(source, data)
        ranges = {name: checkpoint.find(*theirs) for name, theirs in tensors.items()}
        # The checkpoint may store the head again. GGUF marks a tied model by leaving it out.
        if HEAD in checkpoint.tensors:
            begin, end = checkpoint.find(HEAD, tensors["token_embd.weight"][1])
            tied = ranges["token_embd.weight"][0]
            for at in range(0, end - begin, CHUNK):
                stop = min(at + CHUNK, end - begin)
                if data[begin + at:begin + stop] != data[tied + at:tied + stop]:
                    sys.exit(f"error: {HEAD} differs from {EMBEDDING}, but the config ties them")
        extra = set(checkpoint.tensors) - {theirs for theirs, _ in tensors.values()} - {HEAD}
        if extra:
            sys.exit(f"error: {source}: unexpected tensor {min(extra)}")

        kvs = metadata(config)
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
        header += b"".join(key_value(*kv) for kv in kvs.items())
        offset = 0
        for name, (_, shape) in tensors.items():
            # ggml puts the fastest dimension first, so the list turns around and the bytes stay.
            header += string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape[::-1], F32, offset)
            size = 4 * element_count(shape)
            offset += size + padding(size)
        header += bytes(padding(len(header)))

        partial, digest = Path(f"{out}.partial"), hashlib.sha256()
        with open(partial, "wb") as file:
            def write(piece):
                digest.update(piece)
                file.write(piece)

            write(header)
            for begin, end in ranges.values():
                for at in range(begin, end, CHUNK):
                    write(widen(data[at:min(at + CHUNK, end)]))
                write(bytes(padding(2 * (end - begin))))
        partial.rename(out)
    return digest.hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: export_gguf.py CHECKPOINT.safetensors config.json OUT.gguf")
    print(f"wrote {sys.argv[3]}, SHA-256 {export(*sys.argv[1:])}")
