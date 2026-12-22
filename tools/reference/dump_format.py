"""Writes a reference dump in the format `crates/bench` reads, with its evidence.

Needs no package, so the ordinary test run covers it. `crates/bench/src/dump.rs`
describes `index.tsv` and the `.f32` files, `crates/bench/src/evidence.rs` the
other three files.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent / "requirements.txt"


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def require_pins(packages, requirements=REQUIREMENTS, version=installed_version):
    """Stops unless each package is installed at the version in `requirements`."""
    pins = {}
    for line in requirements.read_text().splitlines():
        name, found, pin = line.split("#")[0].strip().partition("==")
        if found:
            pins[name] = pin
    for package in packages:
        pin, actual = pins.get(package), version(package)
        if actual is None:
            sys.exit(f"error: {package} is not installed; see tools/reference/README.md")
        # A build from the PyTorch index has a local suffix, such as `+cpu`.
        if actual.split("+")[0] != pin:
            sys.exit(f"error: {package} is {actual}, not {pin}; see tools/reference/README.md")


def read_ids(path, n_vocab):
    ids = []
    for word in Path(path).read_text().split():
        if not word.isdecimal():
            sys.exit(f"error: {path}: `{word}` is not a token id")
        ids.append(int(word))
        if ids[-1] >= n_vocab:
            sys.exit(f"error: {path}: id {word} is outside the vocabulary of {n_vocab}")
    if not ids:
        sys.exit(f"error: {path} has no token ids")
    return ids


def expected_shapes(config, n):
    """Name -> ne of every tensor of a run of `n` positions, in the order they are computed.

    `ne` is in ggml order: ne0 varies fastest.
    """
    width, hidden, head = config["hidden_size"], config["intermediate_size"], config["head_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]

    def rows(size):
        return (size, n, 1, 1)

    layer = {
        "attn_norm": rows(width),
        "Qcur_proj": (head, heads, n, 1),
        "Qcur_normed": (head, heads, n, 1),
        "Kcur_proj": (head, kv_heads, n, 1),
        "Kcur_normed": (head, kv_heads, n, 1),
        "Vcur": (head, kv_heads, n, 1),
        "Qcur": (head, heads, n, 1),
        "Kcur": (head, kv_heads, n, 1),
        "kqv_out": rows(head * heads),
        "attn_out": rows(width),
        "ffn_inp": rows(width),
        "ffn_norm": rows(width),
        "ffn_gate": rows(hidden),
        "ffn_up": rows(hidden),
        "ffn_swiglu": rows(hidden),
        "ffn_out": rows(width),
        "l_out": rows(width),
    }
    shapes = {f"{name}-{i}": ne for i in range(config["num_hidden_layers"]) for name, ne in layer.items()}
    shapes["result_norm"] = rows(width)
    shapes["result_output"] = shapes["logits"] = rows(config["vocab_size"])
    return shapes


def build_info(*, transformers, torch, compiler, system_info, threads, model, model_sha256, config_sha256,
               dtype, attn_implementation):
    """The lines of BUILD_INFO. A profile fixes some of them; see `crates/bench/src/profile.rs`."""
    return [
        ("engine", "transformers"),
        ("transformers", transformers),
        ("torch", torch),
        ("python", ".".join(platform.python_version_tuple()[:2])),
        ("compiler", compiler),
        ("host", f"{platform.system()} {platform.machine()}"),
        ("system_info", system_info),
        ("threads", threads),
        ("dtype", dtype),
        ("attn_implementation", attn_implementation),
        ("model", model),
        ("model_sha256", model_sha256),
        ("config_sha256", config_sha256),
    ]


class DumpWriter:
    """Writes the tensors in `expected` (name -> ne), each exactly once.

    Files go to `<out>.partial`, which becomes `out` when everything is there.
    So a run that stops half way leaves no dump that looks complete.
    """

    def __init__(self, out, expected):
        self.out, self.expected, self.sums = Path(out), expected, {}
        self.partial = self.out.with_name(self.out.name + ".partial")
        if self.partial.exists():
            shutil.rmtree(self.partial)
        self.partial.mkdir(parents=True)

    def write(self, name, data):
        self.sums[name] = hashlib.sha256(data).hexdigest()
        (self.partial / name).write_bytes(data)

    def add(self, name, ne, data):
        """`data` is the little-endian f32 values, ne0 fastest, as a buffer of bytes."""
        want = self.expected.get(name)
        if want is None:
            sys.exit(f"error: the tensor {name} is not expected")
        if f"{name}.f32" in self.sums:
            sys.exit(f"error: the tensor {name} was computed twice")
        if tuple(ne) != want:
            sys.exit(f"error: the tensor {name} has the shape {tuple(ne)}, not {want}")
        size = 4 * ne[0] * ne[1] * ne[2] * ne[3]
        if len(data) != size:
            sys.exit(f"error: the tensor {name} has {len(data)} bytes, its shape needs {size}")
        self.write(f"{name}.f32", data)

    def finish(self, ids, info):
        missing = [name for name in self.expected if f"{name}.f32" not in self.sums]
        if missing:
            sys.exit(f"error: a tensor was never computed: {' '.join(missing)}")
        index = "".join(f"{name}\tf32\t{','.join(map(str, ne))}\t{name}.f32\n"
                        for name, ne in self.expected.items())
        self.write("index.tsv", index.encode())
        self.write("tokens.txt", (" ".join(map(str, ids)) + "\n").encode())
        self.write("BUILD_INFO", "".join(f"{key}={value}\n" for key, value in info).encode())
        sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(self.sums.items()))
        (self.partial / "SHA256SUMS").write_text(sums)
        if self.out.exists():
            shutil.rmtree(self.out)
        self.partial.rename(self.out)
