#!/usr/bin/env python3
"""Tests of the parts of tools/reference that need no package and no model.

    python3 -I tools/reference/test_reference.py

`crates/bench/tests/hf_reference.rs` runs this in the ordinary test run.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dump_format  # noqa: E402
import export_gguf  # noqa: E402

CONFIG = {
    "model_type": "qwen3",
    "attention_bias": False,
    "head_dim": 2,
    "hidden_act": "silu",
    "hidden_size": 4,
    "intermediate_size": 6,
    "max_position_embeddings": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "vocab_size": 5,
}


def hf_shapes():
    """The tensors of a Qwen3 checkpoint, written out and not taken from the tool."""
    shapes = {"model.embed_tokens.weight": [5, 4]}
    for i in range(2):
        shapes.update({
            f"model.layers.{i}.input_layernorm.weight": [4],
            f"model.layers.{i}.self_attn.q_proj.weight": [8, 4],
            f"model.layers.{i}.self_attn.k_proj.weight": [4, 4],
            f"model.layers.{i}.self_attn.v_proj.weight": [4, 4],
            f"model.layers.{i}.self_attn.o_proj.weight": [4, 8],
            f"model.layers.{i}.self_attn.q_norm.weight": [2],
            f"model.layers.{i}.self_attn.k_norm.weight": [2],
            f"model.layers.{i}.post_attention_layernorm.weight": [4],
            f"model.layers.{i}.mlp.gate_proj.weight": [6, 4],
            f"model.layers.{i}.mlp.up_proj.weight": [6, 4],
            f"model.layers.{i}.mlp.down_proj.weight": [4, 6],
        })
    shapes["model.norm.weight"] = [4]
    shapes["lm_head.weight"] = [5, 4]
    return shapes


def count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def checkpoint():
    """Name -> (dtype, shape, bf16 bytes). Every value is different, but the head is tied."""
    tensors, value = {}, 0x3C00
    for name, shape in hf_shapes().items():
        n = count(shape)
        tensors[name] = ("BF16", shape, struct.pack(f"<{n}H", *range(value, value + n)))
        value += n
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    return tensors


def write_safetensors(path, tensors):
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + data)


def read_gguf(data):
    """A second reader: (metadata, name -> (dims, type, tensor bytes))."""
    at = 0

    def take(fmt):
        nonlocal at
        values = struct.unpack_from("<" + fmt, data, at)
        at += struct.calcsize("<" + fmt)
        return values[0]

    def string():
        nonlocal at
        n = take("Q")
        at += n
        return data[at - n:at].decode()

    assert data[:4] == b"GGUF"
    at = 4
    assert take("I") == 3
    n_tensors, n_kv = take("Q"), take("Q")
    kvs = {}
    for _ in range(n_kv):
        key, kind = string(), take("I")
        kvs[key] = {4: lambda: take("I"), 6: lambda: take("f"), 8: string}[kind]()
    infos = []
    for _ in range(n_tensors):
        name = string()
        dims = [take("Q") for _ in range(take("I"))]
        infos.append((name, dims, take("I"), take("Q")))
    start = (at + 31) // 32 * 32
    tensors = {}
    for name, dims, kind, offset in infos:
        assert offset % 32 == 0
        begin = start + offset
        tensors[name] = (dims, kind, data[begin:begin + 4 * count(dims)])
    return kvs, tensors


class Scratch(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)


class Export(Scratch):
    def export(self, tensors=None, config=None):
        source, out = self.dir / "model.safetensors", self.dir / "model.gguf"
        write_safetensors(source, checkpoint() if tensors is None else tensors)
        config_file = self.dir / "config.json"
        config_file.write_text(json.dumps(CONFIG if config is None else config))
        export_gguf.export(source, config_file, out)
        return out.read_bytes()

    def refused(self, want, **kwargs):
        with self.assertRaises(SystemExit) as caught:
            self.export(**kwargs)
        self.assertIn(want, str(caught.exception))
        self.assertEqual([], list(self.dir.glob("*.gguf*")))

    def test_every_bf16_value_widens_exactly(self):
        every = struct.pack("<65536H", *range(65536))
        want = struct.pack("<65536I", *(v << 16 for v in range(65536)))
        self.assertEqual(want, bytes(export_gguf.widen(every)))
        # The value, too: 1.5 is 0x3FC0 in bf16.
        self.assertEqual(1.5, struct.unpack("<f", export_gguf.widen(b"\xc0\x3f"))[0])

    def test_names_shapes_and_values(self):
        kvs, tensors = read_gguf(self.export())
        source = checkpoint()
        want = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
        for i in range(2):
            for ours, theirs in {
                "attn_norm": "input_layernorm",
                "attn_q": "self_attn.q_proj",
                "attn_k": "self_attn.k_proj",
                "attn_v": "self_attn.v_proj",
                "attn_output": "self_attn.o_proj",
                "attn_q_norm": "self_attn.q_norm",
                "attn_k_norm": "self_attn.k_norm",
                "ffn_norm": "post_attention_layernorm",
                "ffn_gate": "mlp.gate_proj",
                "ffn_up": "mlp.up_proj",
                "ffn_down": "mlp.down_proj",
            }.items():
                want[f"blk.{i}.{ours}.weight"] = f"model.layers.{i}.{theirs}.weight"
        self.assertEqual(sorted(want), sorted(tensors))
        for ours, theirs in want.items():
            dims, kind, data = tensors[ours]
            _, shape, raw = source[theirs]
            self.assertEqual(shape[::-1], dims, ours)
            self.assertEqual(0, kind, ours)
            bits = [v << 16 for v in struct.unpack(f"<{len(raw) // 2}H", raw)]
            self.assertEqual(bits, list(struct.unpack(f"<{len(bits)}I", data)), ours)
        self.assertEqual(
            {
                "general.architecture": "qwen3",
                "general.file_type": 0,
                "qwen3.block_count": 2,
                "qwen3.context_length": 32,
                "qwen3.embedding_length": 4,
                "qwen3.feed_forward_length": 6,
                "qwen3.attention.head_count": 4,
                "qwen3.attention.head_count_kv": 2,
                "qwen3.attention.key_length": 2,
                "qwen3.attention.value_length": 2,
                "qwen3.attention.layer_norm_rms_epsilon": struct.unpack("<f", struct.pack("<f", 1e-6))[0],
                "qwen3.rope.freq_base": 1e6,
                "qwen3.vocab_size": 5,
                "tokenizer.ggml.model": "no_vocab",
            },
            kvs,
        )

    def test_the_same_input_gives_the_same_bytes(self):
        self.assertEqual(self.export(), self.export())

    def test_a_checkpoint_that_does_not_fit_is_refused(self):
        for change, want in [
            (lambda t: t.pop("model.norm.weight"), "has no tensor model.norm.weight"),
            (lambda t: t.update({"model.layers.2.mlp.up_proj.weight": t["model.norm.weight"]}),
             "unexpected tensor model.layers.2.mlp.up_proj.weight"),
            # Square, so only the values could show a wrong transposition.
            (lambda t: t.update({"model.norm.weight": ("BF16", [2, 2], t["model.norm.weight"][2])}),
             "model.norm.weight is BF16 [2, 2], not BF16 [4]"),
            (lambda t: t.update({"model.norm.weight": ("F16", [4], t["model.norm.weight"][2])}),
             "model.norm.weight is F16 [4], not BF16 [4]"),
            (lambda t: t.update({"model.norm.weight": ("BF16", [4], bytes(10))}),
             "model.norm.weight has 10 bytes, its shape needs 8"),
            (lambda t: t.update({"lm_head.weight": ("BF16", [5, 4], bytes(40))}),
             "lm_head.weight differs from model.embed_tokens.weight"),
        ]:
            tensors = checkpoint()
            change(tensors)
            with self.subTest(want):
                self.refused(want, tensors=tensors)

    def test_a_truncated_checkpoint_is_refused(self):
        tensors = checkpoint()
        write_safetensors(self.dir / "whole", tensors)
        whole = (self.dir / "whole").read_bytes()
        (self.dir / "cut").write_bytes(whole[:-1])
        config_file = self.dir / "config.json"
        config_file.write_text(json.dumps(CONFIG))
        with self.assertRaises(SystemExit) as caught:
            export_gguf.export(self.dir / "cut", config_file, self.dir / "model.gguf")
        self.assertIn("ends outside the file", str(caught.exception))

    def test_the_head_may_be_absent_because_it_is_tied(self):
        tensors = checkpoint()
        with_head = self.export(tensors=tensors)
        del tensors["lm_head.weight"]
        self.assertEqual(with_head, self.export(tensors=tensors))

    def test_a_config_the_export_does_not_describe_is_refused(self):
        for key, value in [
            ("model_type", "llama"),
            ("attention_bias", True),
            ("hidden_act", "gelu"),
            ("rope_scaling", {"type": "linear", "factor": 2.0}),
            ("tie_word_embeddings", False),
            ("use_sliding_window", True),
        ]:
            with self.subTest(key):
                self.refused(f"{key} is", config=dict(CONFIG, **{key: value}))


INFO = {
    "transformers": "5",
    "torch": "2",
    "compiler": "clang",
    "system_info": "x",
    "threads": 1,
    "model": "m.safetensors",
    "model_sha256": "a" * 64,
    "config_sha256": "b" * 64,
    "dtype": "float32",
    "attn_implementation": "eager",
}


class Writer(Scratch):
    def setUp(self):
        super().setUp()
        self.out = self.dir / "2"
        self.expected = {"b": (3, 2, 1, 1), "a": (2, 2, 2, 1)}

    def test_a_dump_has_the_expected_order_and_checksums(self):
        w = dump_format.DumpWriter(self.out, self.expected)
        w.add("a", (2, 2, 2, 1), struct.pack("<8f", *range(8)))
        w.add("b", (3, 2, 1, 1), struct.pack("<6f", *range(6)))
        self.assertFalse(self.out.exists())
        w.finish([7, 9], dump_format.build_info(**INFO))
        self.assertEqual(
            "b\tf32\t3,2,1,1\tb.f32\na\tf32\t2,2,2,1\ta.f32\n", (self.out / "index.tsv").read_text())
        self.assertEqual("7 9\n", (self.out / "tokens.txt").read_text())
        sums = dict(line.split("  ")[::-1] for line in (self.out / "SHA256SUMS").read_text().splitlines())
        self.assertEqual({"BUILD_INFO", "a.f32", "b.f32", "index.tsv", "tokens.txt"}, set(sums))
        for name, digest in sums.items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), digest)
        self.assertEqual([self.out], list(self.dir.iterdir()))

    def test_a_new_dump_replaces_the_old_one(self):
        self.out.mkdir()
        (self.out / "old.f32").write_text("")
        w = dump_format.DumpWriter(self.out, {"a": (1, 1, 1, 1)})
        w.add("a", (1, 1, 1, 1), bytes(4))
        w.finish([7], dump_format.build_info(**INFO))
        self.assertFalse((self.out / "old.f32").exists())
        self.assertTrue((self.out / "a.f32").exists())

    def test_a_python_patch_release_does_not_change_the_evidence(self):
        """A profile pins the checksum of BUILD_INFO, and equal tensors should pass it."""
        python = dict(dump_format.build_info(**INFO))["python"]
        self.assertEqual("%d.%d" % sys.version_info[:2], python)

    def test_a_tensor_that_is_not_as_expected_is_refused(self):
        w = dump_format.DumpWriter(self.out, self.expected)
        good = ("a", (2, 2, 2, 1), bytes(32))
        w.add(*good)
        for args, want in [
            (good, "a was computed twice"),
            (("c", (1, 1, 1, 1), bytes(4)), "c is not expected"),
            (("b", (2, 3, 1, 1), bytes(24)), "b has the shape (2, 3, 1, 1), not (3, 2, 1, 1)"),
            (("b", (3, 2, 1, 1), bytes(20)), "b has 20 bytes, its shape needs 24"),
        ]:
            with self.subTest(want), self.assertRaises(SystemExit) as caught:
                w.add(*args)
            self.assertIn(want, str(caught.exception))

    def test_an_unfinished_dump_does_not_look_complete(self):
        w = dump_format.DumpWriter(self.out, self.expected)
        w.add("a", (2, 2, 2, 1), bytes(32))
        with self.assertRaises(SystemExit) as caught:
            w.finish([7, 9], dump_format.build_info(**INFO))
        self.assertIn("was never computed: b", str(caught.exception))
        self.assertFalse(self.out.exists())
        # A second run starts from nothing.
        dump_format.DumpWriter(self.out, self.expected)
        self.assertEqual([], list((self.dir / "2.partial").iterdir()))

    def test_the_tensors_of_a_run(self):
        shapes = dump_format.expected_shapes(CONFIG, 3)
        q, kv, row, hidden = (2, 4, 3, 1), (2, 2, 3, 1), (4, 3, 1, 1), (6, 3, 1, 1)
        layer = {
            "attn_norm": row, "Qcur_proj": q, "Qcur_normed": q, "Kcur_proj": kv, "Kcur_normed": kv, "Vcur": kv,
            "Qcur": q, "Kcur": kv, "kqv_out": (8, 3, 1, 1), "attn_out": row, "ffn_inp": row, "ffn_norm": row,
            "ffn_gate": hidden, "ffn_up": hidden, "ffn_swiglu": hidden, "ffn_out": row, "l_out": row,
        }
        want = [(f"{name}-{i}", ne) for i in range(2) for name, ne in layer.items()]
        want += [("result_norm", row), ("result_output", (5, 3, 1, 1)), ("logits", (5, 3, 1, 1))]
        self.assertEqual(want, list(shapes.items()))

    def test_token_ids(self):
        path = self.dir / "ids.txt"
        path.write_text("3 1\n4\n")
        self.assertEqual([3, 1, 4], dump_format.read_ids(path, 5))
        for text, want in [("", "has no token ids"), ("1 x", "`x` is not a token id"),
                           ("1 -1", "`-1` is not a token id"), ("1 5", "id 5 is outside the vocabulary of 5")]:
            path.write_text(text)
            with self.subTest(text), self.assertRaises(SystemExit) as caught:
                dump_format.read_ids(path, 5)
            self.assertIn(want, str(caught.exception))


class Pins(Scratch):
    def test_a_package_at_another_version_is_refused(self):
        requirements = self.dir / "requirements.txt"
        requirements.write_text("# comment\ntorch==2.16.0  # via x\nnumpy==2.5.5\n")
        installed = {"torch": "2.16.0+cpu", "numpy": "2.5.5"}
        dump_format.require_pins(["torch", "numpy"], requirements, installed.get)
        for wrong, want in [("2.15.0", "torch is 2.15.0, not 2.16.0"), (None, "torch is not installed")]:
            with self.subTest(want), self.assertRaises(SystemExit) as caught:
                dump_format.require_pins(["torch"], requirements, {"torch": wrong}.get)
            self.assertIn(want, str(caught.exception))
        with self.assertRaises(SystemExit):
            dump_format.require_pins(["scipy"], requirements, installed.get)


if __name__ == "__main__":
    unittest.main()
