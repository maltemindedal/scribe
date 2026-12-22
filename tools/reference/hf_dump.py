#!/usr/bin/env python3
"""Dump the activations and logits of Qwen3 in Hugging Face transformers.

    python3 hf_dump.py CHECKPOINT.safetensors config.json OUT_DIR IDS.txt...

Runs each list of token ids as one teacher-forced pass, in float32 with eager
attention, and writes OUT_DIR/<number of ids>/. `cargo xtask reference` runs
this. README.md describes the tensors.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_format import DumpWriter, build_info, expected_shapes, read_ids, require_pins  # noqa: E402

require_pins(["torch", "transformers", "safetensors", "numpy"])

# Before the imports, which read them. One thread, so that the number of cores
# cannot change a sum.
THREADS = 1
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VECLIB_MAXIMUM_THREADS=str(THREADS))

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.models.qwen3 import modeling_qwen3  # noqa: E402


def load(checkpoint, config):
    """The model in float32. `from_pretrained` needs the two files under fixed names."""
    with tempfile.TemporaryDirectory() as scratch:
        os.symlink(Path(checkpoint).resolve(), Path(scratch, "model.safetensors"))
        os.symlink(Path(config).resolve(), Path(scratch, "config.json"))
        model, loading = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(
            scratch, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
            output_loading_info=True)
    problems = {key: value for key, value in loading.items() if value}
    if problems:
        sys.exit(f"error: the checkpoint does not fit the model: {problems}")
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {torch.float32}:
        sys.exit(f"error: the weights are {dtypes}, not float32")
    if model.config._attn_implementation != "eager":
        sys.exit(f"error: attention is {model.config._attn_implementation}, not eager")
    return model.eval()


def capture(model, add):
    """Hands each intermediate result to `add(name, tensor)`, with one row per position."""
    def output(module, name):
        module.register_forward_hook(lambda _, args, out: add(name, out[0]))

    def argument(module, name):
        module.register_forward_pre_hook(lambda _, args: add(name, args[0][0]))

    def heads(module, name, head_dim):
        module.register_forward_hook(lambda _, args, out: add(name, out[0].unflatten(-1, (-1, head_dim))))

    for i, layer in enumerate(model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        output(layer.input_layernorm, f"attn_norm-{i}")
        heads(attn.q_proj, f"Qcur_proj-{i}", attn.head_dim)
        heads(attn.k_proj, f"Kcur_proj-{i}", attn.head_dim)
        heads(attn.v_proj, f"Vcur-{i}", attn.head_dim)
        output(attn.q_norm, f"Qcur_normed-{i}")
        output(attn.k_norm, f"Kcur_normed-{i}")
        argument(attn.o_proj, f"kqv_out-{i}")
        output(attn.o_proj, f"attn_out-{i}")
        argument(layer.post_attention_layernorm, f"ffn_inp-{i}")
        output(layer.post_attention_layernorm, f"ffn_norm-{i}")
        output(mlp.gate_proj, f"ffn_gate-{i}")
        output(mlp.up_proj, f"ffn_up-{i}")
        argument(mlp.down_proj, f"ffn_swiglu-{i}")
        output(mlp.down_proj, f"ffn_out-{i}")
        output(layer, f"l_out-{i}")
    output(model.model.norm, "result_norm")
    output(model.lm_head, "result_output")

    # RoPE is a function and not a module. The layers call it in order, and it
    # returns [batch, heads, positions, head_dim].
    rotate, layers = modeling_qwen3.apply_rotary_pos_emb, len(model.model.layers)
    calls = 0

    def rotate_and_capture(*args, **kwargs):
        nonlocal calls
        q, k = rotate(*args, **kwargs)
        add(f"Qcur-{calls % layers}", q[0].transpose(0, 1))
        add(f"Kcur-{calls % layers}", k[0].transpose(0, 1))
        calls += 1
        return q, k

    modeling_qwen3.apply_rotary_pos_emb = rotate_and_capture


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def torch_build():
    """The compiler, and what decides the kernels that torch uses."""
    lines = [line.strip(" -") for line in torch.__config__.show().splitlines()]
    compiler = next(line for line in lines if line.lower().startswith(("clang", "gcc")))
    settings = next(line for line in lines if line.startswith("Build settings: "))
    blas = next(part for part in settings.split(", ") if "BLAS_INFO=" in part).split("BLAS_INFO=")[1]
    return compiler, f"CPU capability {torch.backends.cpu.get_cpu_capability()}, BLAS {blas}"


def evidence(model, checkpoint, config_file):
    """The lines of BUILD_INFO for a run of `model`, which came from the two files."""
    compiler, system_info = torch_build()
    return build_info(
        transformers=transformers.__version__, torch=torch.__version__, compiler=compiler, system_info=system_info,
        threads=torch.get_num_threads(), model=Path(checkpoint).name, model_sha256=sha256(checkpoint),
        config_sha256=sha256(config_file), dtype=str(model.dtype).removeprefix("torch."),
        attn_implementation=model.config._attn_implementation)


def set_up():
    """Settles what could change a sum. Call it before the model is loaded."""
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)


def dump(model, config, info, out_dir, runs, keep=lambda name: True):
    """Runs each list of ids and writes the tensors whose name `keep` accepts."""
    writer = None

    def add(name, tensor):
        if tensor.dtype != torch.float32:
            sys.exit(f"error: {name} is {tensor.dtype}, not float32")
        if not keep(name):
            return
        # ggml order is the reverse of the shape here, and the values keep their order.
        ne = [*reversed(tensor.shape), 1, 1][:4]
        writer.add(name, ne, memoryview(tensor.contiguous().numpy()).cast("B"))

    capture(model, add)
    for ids in runs:
        shapes = {name: ne for name, ne in expected_shapes(config, len(ids)).items() if keep(name)}
        writer = DumpWriter(Path(out_dir, str(len(ids))), shapes)
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits
        add("logits", logits[0])
        writer.finish(ids, info)
        print(f"dumped {len(ids)} positions, {len(writer.expected)} tensors -> {writer.out}", flush=True)


def main():
    if len(sys.argv) < 5:
        sys.exit("usage: hf_dump.py CHECKPOINT.safetensors config.json OUT_DIR IDS.txt...")
    checkpoint, config_file, out_dir, *id_files = sys.argv[1:]
    config = json.loads(Path(config_file).read_text())
    runs = [read_ids(path, config["vocab_size"]) for path in id_files]
    set_up()
    model = load(checkpoint, config_file)
    dump(model, config, evidence(model, checkpoint, config_file), out_dir, runs)


if __name__ == "__main__":
    main()
