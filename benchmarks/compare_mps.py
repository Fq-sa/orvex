"""Compare warmed, synchronized FP32 workloads on a single Apple GPU."""
import argparse
import csv
import ctypes
import os
import sys
from time import perf_counter_ns

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import numpy as np
import torch
from torch.nn import functional as F

OPS = ["mm", "gelu", "swiglu", "rms", "attention", "attention_grad", "linear_ce", "layer"]
CASES = [("mm", n, n) for n in (256, 512, 1024, 2048, 4096)]
CASES += [(op, n, 1024) for op in ("gelu", "swiglu", "rms", "layer") for n in (64, 1024, 4096)]
CASES += [(op, n, 256) for op in ("attention", "attention_grad") for n in (64, 128, 256, 512, 1024)]
CASES += [("linear_ce", 256, n) for n in (256, 1024, 2048)]


def setup(lib, op, n, d, seed):
    if lib is not None and not lib.prepare(OPS.index(op), n, d):
        raise RuntimeError("Metal initialization failed")
    rng = np.random.default_rng(seed)
    attn = op.startswith("attention")
    args = []

    def put(shape, labels=False):
        a = (rng.integers(0, d, shape, dtype=np.int32) if labels else
             rng.uniform(-.25, .25, shape).astype(np.float32))
        if lib is not None:
            ctypes.memmove(lib.address(len(args)), a.ctypes.data, a.nbytes)
        if attn:
            a = a.reshape(1, n, 4, d // 4).transpose(0, 2, 1, 3).copy()
        args.append(torch.from_numpy(a.astype(np.int64) if labels else a).to("mps"))

    put((n, d))
    if op in ("mm", "swiglu"):
        put((n, d))
    if op in ("rms", "layer"):
        put((d,))
        if op == "layer":
            put((d,))
    if op == "linear_ce":
        put((d, d))
        put((n,), labels=True)
        args[1].requires_grad_()
        upstream = torch.full((n,), 1.0 / n, device="mps")
    if attn:
        for _ in range(3 if op == "attention_grad" else 2):
            put((n, d))
        if op == "attention_grad":
            for t in args[:3]:
                t.requires_grad_()

    out = torch.empty_like(args[0]) if op == "mm" else None

    def pytorch():
        if op == "mm":
            return (torch.mm(*args, out=out),)
        if op == "gelu":
            return (F.gelu(args[0], approximate="tanh"),)
        if op == "swiglu":
            return (F.silu(args[0]) * args[1],)
        if op == "rms":
            return (F.rms_norm(args[0], (d,), args[1], 1e-6),)
        if op == "layer":
            return (F.layer_norm(args[0], (d,), args[1], args[2], 1e-5),)
        if attn:
            y = F.scaled_dot_product_attention(*args[:3], is_causal=True)
            if op == "attention_grad":
                return (y, *torch.autograd.grad(y, args[:3], args[3]))
            return (y,)
        y = args[0] @ args[1]
        loss = F.cross_entropy(y, args[2], reduction="none")
        return y, loss, torch.autograd.grad(loss, args[1], upstream)[0]

    def check(tensors):
        errors = []
        slots = (4, 6, 7) if op == "linear_ce" else (4, 5, 6, 7)
        for slot, t in zip(slots, tensors):
            assert t.device.type == "mps"
            a = t.detach().cpu().numpy()
            if attn:
                a = a.transpose(0, 2, 1, 3)
            b = np.ctypeslib.as_array((ctypes.c_float * a.size).from_address(lib.address(slot)))
            diff = np.abs(a.reshape(-1) - b)
            errors.append(float(diff.max()))
        if not np.isfinite(errors).all() or max(errors) > 2e-4:
            raise RuntimeError((op, n, d, seed, errors))
        return max(errors)

    torch.mps.synchronize()
    return pytorch, check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library")
    parser.add_argument("--parity", action="store_true")
    a = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required")
    lib = ctypes.CDLL(a.library)
    lib.address.restype = ctypes.c_void_p
    print("PyTorch", torch.__version__, "MPS, fallback disabled", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("op n d seed rep first orvex_ms torch_ms max_abs".split())
    cases = CASES if not a.parity else [
        ("attention_grad", n, h * 4) for n in (1, 8, 17, 64, 127, 128, 257, 512)
        for h in (1, 7, 31, 32, 33, 64, 96, 128, 129, 256, 320, 512, 1024)]
    for seed in (19, 43, 71):
        for op, n, d in cases:
            pt, check = setup(lib, op, n, d, seed)
            for i in range(1 if a.parity else 5):
                if not lib.run_metal():
                    raise RuntimeError("No completed Metal work")
                check(pt())
            for rep in range(1 if a.parity else 21):
                order = (rep + seed // 10) % 2
                elapsed = [None, None]
                for engine in (order, 1-order):
                    start = perf_counter_ns()
                    if engine == 0:
                        ok = lib.run_metal()
                    else:
                        tensors = pt()
                        torch.mps.synchronize()
                    elapsed[engine] = (perf_counter_ns()-start)/1e6
                if not ok:
                    raise RuntimeError("GPU submission failed")
                err = check(tensors)
                writer.writerow([op, n, d, seed, rep, order, *elapsed, err])
                del tensors
            sys.stdout.flush()


if __name__ == "__main__":
    main()
