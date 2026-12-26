#!/usr/bin/env python3
"""Prepare local Qwen3.5-4B text weights or tokenized examples for orvex-qwen35."""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np


def quantize(rows):
    """Each row contains groups of 64 weights, even index in the low nibble."""
    groups = rows.astype(np.float32, copy=False).reshape(-1, 64)
    if not np.isfinite(groups).all():
        raise ValueError("Non-finite Q4 input")
    scale = np.max(np.abs(groups), axis=1) / 7
    scale = np.maximum(scale, np.finfo(np.float16).tiny).astype("<f2")
    if not np.isfinite(scale).all():
        raise ValueError("Scale outside FP16 range")
    q = (np.clip(np.rint(groups / scale[:, None]), -8, 7) + 8).astype(np.uint8)
    return q[:, ::2] | (q[:, 1::2] << 4), scale


def write_tensor(output, source, bf16):
    shape = list(source.shape)
    start = output.tell()
    if source.ndim == 2:
        if shape[1] % 64:
            raise ValueError("Expected a multiple of 64 columns")
        packed_bytes = source.size // 2
        scales = []
        for first in range(0, shape[0], 512):
            chunk = source[first:first + 512]
            if bf16:
                chunk = (chunk.astype("<u4") << 16).view("<f4")
            packed, scale = quantize(chunk)
            output.write(packed.tobytes())
            scales.append(scale)
        for scale in scales:
            output.write(scale.tobytes())
        return dict(kind="q4", shape=shape, packed_offset=start, packed_bytes=packed_bytes,
                    scales_offset=start + packed_bytes, scales_bytes=source.size // 32)
    if source.ndim not in (1, 3):
        raise ValueError(f"Unexpected text tensor shape {shape}")
    values = (source.astype("<u4") << 16).view("<f4") if bf16 else source.astype("<f4")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite weight")
    output.write(values.tobytes())
    return dict(kind="f32", shape=shape, offset=start, bytes=values.nbytes)


def tensors(path):
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if not 0 < length <= 100 * 1024**2:
            raise ValueError(f"Invalid safetensors header in {path}")
        header = json.loads(f.read(length))
    size = path.stat().st_size - length - 8
    for name, meta in header.items():
        if not name.startswith("model.language_model."):
            continue
        dtype = np.dtype({"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[meta["dtype"]])
        first, last = meta["data_offsets"]
        shape = tuple(meta["shape"])
        if (not shape or min(shape) <= 0 or not 0 <= first < last <= size
                or math.prod(shape) * dtype.itemsize != last - first):
            raise ValueError(f"Invalid tensor {name}")
        yield name, np.memmap(path, dtype=dtype, mode="r", offset=8 + length + first, shape=shape), meta["dtype"] == "BF16"


def weights(args):
    root, dest = args.source, args.output
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    dims = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "intermediate_size", "vocab_size", "full_attention_interval"]
    if [cfg[k] for k in dims] != [2560, 32, 16, 4, 256, 9216, 248320, 4]:
        raise ValueError("Expected Qwen3.5-4B text model")
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory, {dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "q4"
        work.mkdir()
        manifest = {}
        with (work / "weights.orvxq4").open("wb") as out:
            for path in sorted(root.glob("model*.safetensors")):
                for name, source, bf16 in tensors(path):
                    if name in manifest:
                        raise ValueError(f"Duplicate tensor {name}")
                    manifest[name] = write_tensor(out, source, bf16)
        if len(manifest) != 426:
            raise ValueError(f"Expected 426 text tensors, found {len(manifest)}. Check model shards.")
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("config.json", "tokenizer.json"):
            if (root / name).is_file():
                shutil.copyfile(root / name, work / name)
        work.rename(dest)


def examples(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    if not hasattr(tok, "encode"):
        tok = tok.compile()
    records = []
    with args.source.open(encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if "text" in row:
                prefix = []
                target = row["text"]
            else:
                prefix = tok.encode(row["prompt"], add_special_tokens=False).ids
                target = row["response"]
            tokens = prefix + tok.encode(target, add_special_tokens=False).ids
            if len(tokens) <= max(1, len(prefix)) or min(tokens) < 0 or max(tokens) >= 248320:
                raise ValueError("Invalid token IDs or no prediction targets")
            records.append(" ".join(map(str, [len(prefix)] + tokens)))
    if not records:
        raise ValueError("No examples")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="ascii") as out:
        out.write("\n".join(records) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, fn in (("weights", weights), ("examples", examples)):
        command = sub.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
        command.set_defaults(run=fn)
        if name == "examples":
            command.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)
