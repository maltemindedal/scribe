#!/usr/bin/env python3
"""Write the gguf-py results that `crates/kernels/tests/golden.rs` compares with.

    python3 tools/dequant_goldens.py models/Qwen3-0.6B-Q8_0.gguf \\
        models/SmolLM2-135M-Instruct-Q8_0.gguf \\
        models/qwen2.5-0.5b-instruct-q4_k_m.gguf

regenerates everything in crates/kernels/tests/golden/. It always writes the
synthetic blocks and the conversion digests, and adds samples of every
quantised type found in each model file named on the command line. The output
depends only on the arguments, gguf-py and the model files.

Each fixture is a pair: `<source>.<type>.blocks` holds the raw blocks and
`<source>.<type>.f32` holds their values as little-endian f32.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import tomllib
from pathlib import Path

from gguf_dump import ROOT, fnv1a64, require_pin

require_pin()

import numpy as np  # noqa: E402  (after the version check)
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

GOLDEN = ROOT / "crates/kernels/tests/golden"
MANIFEST = ROOT / "crates/xtask/models.toml"

# Values per plain type in a synthetic fixture.
PLAIN = (T.F32, T.F16, T.BF16)
PLAIN_VALUES = 64

# Byte offsets of the f16 scale, and of the f16 minimum where there is one.
SCALES = {
    T.Q4_0: (0,),
    T.Q4_1: (0, 2),
    T.Q5_0: (0,),
    T.Q5_1: (0, 2),
    T.Q8_0: (0,),
    T.Q2_K: (80, 82),
    T.Q3_K: (108,),
    T.Q4_K: (0, 2),
    T.Q5_K: (0, 2),
    T.Q6_K: (208,),
}

ZERO, NEG_ZERO, ONE, NEGATIVE = 0x0000, 0x8000, 0x3C00, 0xBE01
SUBNORMAL, NEG_SUBNORMAL, LARGEST = 0x0001, 0x83FF, 0x7BFF
INF, NEG_INF, NAN = 0x7C00, 0xFC00, 0x7E00

# (scale, minimum). Each non-finite value meets a finite partner, so that one
# does not hide the other.
EXTREMES = (
    (ZERO, NEGATIVE),
    (NEGATIVE, NEG_ZERO),
    (SUBNORMAL, NEG_SUBNORMAL),
    (LARGEST, SUBNORMAL),
    (INF, ONE),
    (ONE, NEG_INF),
    (NAN, ONE),
    (ONE, NAN),
)


def noise(label: str, size: int) -> bytes:
    """`size` bytes that depend only on `label`, not on a numpy version."""
    return hashlib.shake_256(label.encode()).digest(size)


def synthetic(qtype: T, count: int) -> bytes:
    if qtype in PLAIN:
        return plain(qtype, count)
    size = GGML_QUANT_SIZES[qtype][1]
    offsets = SCALES[qtype]

    def block(payload: bytes, scales) -> bytes:
        out = bytearray(payload)
        for offset, scale in zip(offsets, scales):
            struct.pack_into("<H", out, offset, scale)
        return bytes(out)

    # Without a minimum, a pair that varies only the minimum adds nothing.
    extremes = [e for e in EXTREMES if len(offsets) == 2 or e[0] != ONE]
    out = [
        block(noise(f"{qtype.name} extreme {i}", size), scales)
        for i, scales in enumerate(extremes)
    ]
    out.append(b"\xff" * size)
    out.append(block(b"\xff" * size, (ONE, NEGATIVE)))
    for i in range(count):
        scales = struct.unpack("<2H", noise(f"{qtype.name} scales {i}", 4))
        # Clearing the top exponent bit keeps a random scale finite.
        out.append(block(noise(f"{qtype.name} {i}", size), [s & 0xBFFF for s in scales]))
    return b"".join(out)


def plain(qtype: T, count: int) -> bytes:
    values = PLAIN_VALUES * count
    if qtype == T.F32:
        special = [0, 1 << 31, 1, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0xFFFFFFFF]
        return struct.pack("<8I", *special) + noise("F32", 4 * (values - 8))
    exponent = 0x7C00 if qtype == T.F16 else 0x7F80
    special = [ZERO, NEG_ZERO, SUBNORMAL, 0x8001, exponent, exponent | 0x8000, 0x7FFF, 0xFFFF]
    words = struct.unpack(f"<{values - 8}H", noise(qtype.name, 2 * (values - 8)))
    if qtype == T.F16:
        # numpy quiets a signalling NaN only where the hardware does it.
        words = [w | 0x0200 if (w & 0x7FFF) > exponent else w for w in words]
    return struct.pack(f"<{values}H", *special, *words)


def write_pair(out: Path, source: str, qtype: T, blocks: bytes) -> None:
    with np.errstate(all="ignore"):
        values = dequantize(np.frombuffer(blocks, dtype=np.uint8), qtype)
    assert values.dtype == np.float32
    if qtype not in PLAIN:
        # The sign and payload of a computed NaN depend on the machine.
        values = np.where(np.isnan(values), np.float32(np.nan), values)
    stem = f"{source}.{qtype.name}"
    (out / f"{stem}.blocks").write_bytes(blocks)
    (out / f"{stem}.f32").write_bytes(values.astype("<f4").tobytes())
    print(f"{stem}: {len(blocks)} bytes, {values.size} values")


def write_digests(out: Path) -> None:
    """numpy's conversions, hashed because the tables are too large to commit."""
    with np.errstate(all="ignore"):
        half = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
        wide = half.view(np.float16).astype(np.float32)
        bits = wide.view(np.uint32)
        # Quiet every NaN, as in `plain`.
        bits = np.where(np.isnan(wide), bits | 0x00400000, bits)
        # Every f32 whose low 12 bits are 0xfff, 0 or 1. An f16 keeps at most
        # 10 mantissa bits, so this has every tie and both of its neighbours.
        high = np.arange(1 << 20, dtype=np.uint32) << 12
        single = (high[:, None] | np.array([0, 1, 0xFFF], dtype=np.uint32)).ravel()
        narrow = single.view(np.float32).astype(np.float16)
        # The payload of a narrowed NaN depends on the machine.
        narrow = np.where(np.isnan(narrow), np.uint16(NAN), narrow.view(np.uint16))
    for name, data in (
        ("f16_to_f32", bits.astype("<u4").tobytes()),
        ("f32_to_f16", narrow.astype("<u2").tobytes()),
    ):
        digest = fnv1a64([data])
        (out / f"{name}.fnv1a64").write_text(f"{digest:016x}\n")
        print(f"{name}: {digest:016x}")


def pinned(path: Path) -> dict:
    """The manifest entry of a model file, after checking its SHA-256."""
    models = tomllib.loads(MANIFEST.read_text())["model"]
    entry = next((m for m in models if m["dest"] == path.name), None)
    if entry is None:
        raise SystemExit(f"{path.name} is not a pinned model in {MANIFEST}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise SystemExit(f"{path}: SHA-256 {digest}, the manifest has {entry['sha256']}")
    return entry


def write_samples(out: Path, path: Path, count: int) -> None:
    """`count` blocks from the first, middle and last tensor of each type."""
    by_type: dict[T, list] = {}
    for tensor in GGUFReader(path).tensors:
        if tensor.tensor_type not in PLAIN:
            by_type.setdefault(tensor.tensor_type, []).append(tensor)
    for qtype, tensors in by_type.items():
        size = GGML_QUANT_SIZES[qtype][1]
        chosen = {t.name: t for t in (tensors[0], tensors[len(tensors) // 2], tensors[-1])}
        blocks = [t.data.reshape(-1)[: count * size].tobytes() for t in chosen.values()]
        write_pair(out, path.stem, qtype, b"".join(blocks))
        print(f"  from {', '.join(chosen)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", nargs="*", type=Path, help="pinned GGUF file to sample")
    parser.add_argument("--out", type=Path, default=GOLDEN, help="output directory")
    parser.add_argument(
        "--blocks", type=int, default=3, help="random blocks per type, and blocks per sampled tensor"
    )
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be at least 1")
    # Check every file before writing anything.
    out = args.out.resolve()
    committed = out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "models")
    for path in args.model:
        licence = pinned(path)["license"]
        if committed and licence != "Apache-2.0":
            raise SystemExit(
                f"{path.name}: licence {licence!r}, so its data cannot be committed. Use --out."
            )
    args.out.mkdir(parents=True, exist_ok=True)
    write_digests(args.out)
    for qtype in (*PLAIN, *SCALES):
        write_pair(args.out, "synthetic", qtype, synthetic(qtype, args.blocks))
    for path in args.model:
        write_samples(args.out, path, args.blocks)


if __name__ == "__main__":
    main()
