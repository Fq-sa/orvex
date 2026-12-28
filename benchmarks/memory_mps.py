"""Run each framework, workload and seed in a fresh process on Apple Silicon."""
import csv
import ctypes
import gc
import os
import statistics
import subprocess
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
cases = [("mm", 2048, 2048), ("mm", 4096, 4096),
         ("gelu", 4096, 1024), ("swiglu", 4096, 1024),
         ("rms", 4096, 1024), ("layer", 4096, 1024),
         ("attention", 1024, 256), ("attention_grad", 1024, 256),
         ("linear_ce", 256, 2048)]
seeds = [19, 43, 71]


def worker(folder, engine, op, n, d, seed):
    import numpy as np
    probe = ctypes.CDLL(str(folder / "memory_probe.dylib"))
    probe.metal_bytes.restype = probe.resident_bytes.restype = ctypes.c_uint64
    if engine == "torch":
        from compare_mps import setup, torch
        assert torch.backends.mps.is_available()
    else:
        lib = ctypes.CDLL(str(folder / "liborvex-comparison.dylib"))
        lib.address.restype = ctypes.c_void_p
        lib.comparison_buffer_bytes.restype = ctypes.c_size_t
    gc.collect()
    base = [probe.metal_bytes(), probe.resident_bytes()]
    if engine == "torch":
        run, _ = setup(None, op, n, d, seed)
    else:
        kinds = ["mm", "gelu", "swiglu", "rms", "attention", "attention_grad", "linear_ce", "layer"]
        if not lib.prepare(kinds.index(op), n, d):
            raise RuntimeError("Metal unavailable")
        shapes = [(n, d)]
        if op in ("mm", "swiglu"):
            shapes.append((n, d))
        if op in ("rms", "layer"):
            shapes.extend([(d,)] * (2 if op == "layer" else 1))
        if op.startswith("attention"):
            shapes *= 4 if op == "attention_grad" else 3
        if op == "linear_ce":
            shapes.extend([(d, d), (n,)])
        rng = np.random.default_rng(seed)
        for i, shape in enumerate(shapes):
            a = (rng.integers(0, d, shape, dtype=np.int32) if op == "linear_ce" and i == 2
                 else rng.uniform(-.25, .25, shape).astype(np.float32))
            ctypes.memmove(lib.address(i), a.ctypes.data, a.nbytes)
            del a
    gc.collect()
    for i in range(15):
        if engine == "torch":
            out = run()
            torch.mps.synchronize()
        elif not lib.run_metal():
            raise RuntimeError("Metal submission failed")
        if i >= 5:
            gpu, rss = probe.metal_bytes(), probe.resident_bytes()
            live = (torch.mps.current_allocated_memory() if engine == "torch"
                    else lib.comparison_buffer_bytes())
            if min(gpu, rss, base[1], live) <= 0:
                raise RuntimeError("Invalid memory reading")
            print(op, n, d, seed, engine, i-5, *base, gpu, rss, live, sep=",")
        if engine == "torch":
            del out


def run_all(folder, dest):
    with (dest / "memory.csv").open("w") as f:
        print("op,n,d,seed,engine,rep,base_gpu,base_rss,gpu,rss,live", file=f, flush=True)
        for op, n, d in cases:
            for j, seed in enumerate(seeds):
                for engine in (["orvex", "torch"] if j % 2 == 0 else ["torch", "orvex"]):
                    subprocess.run([sys.executable, __file__, str(folder), engine, op,
                                    str(n), str(d), str(seed)], stdout=f, check=True)


def summarize(dest):
    rows = list(csv.DictReader((dest / "memory.csv").open()))
    assert len(rows) == len(cases)*len(seeds)*20
    with (dest / "memory-summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["op", "n", "d"] + [f"{k}_{e}" for k in ("gpu", "rss", "rss_growth", "live")
                                        for e in ("orvex", "torch", "saved_mib", "saved_pct")])
        for op, n, d in cases:
            result = [op, n, d]
            for k in ("gpu", "rss", "rss_growth", "live"):
                pair = []
                for engine in ("orvex", "torch"):
                    samples = []
                    for seed in seeds:
                        group = [r for r in rows if (r["op"], int(r["n"]), int(r["d"]), int(r["seed"]),
                                                     r["engine"]) == (op, n, d, seed, engine)]
                        assert [int(r["rep"]) for r in group] == list(range(10))
                        samples.append(statistics.median(
                            int(r["rss"])-int(r["base_rss"]) if k == "rss_growth" else int(r[k])
                            for r in group))
                    pair.append(statistics.median(samples)/2**20)
                a, b = pair
                result.extend([a,b,b-a,100*(b-a)/b if b>0 else ""])
            w.writerow(result)


if __name__ == "__main__":
    if len(sys.argv) == 7:
        worker(Path(sys.argv[1]), *sys.argv[2:4], *map(int,sys.argv[4:]))
    else:
        if sys.argv[1] != "--summarize":
            run_all(Path(sys.argv[1]), Path(sys.argv[2]))
        summarize(Path(sys.argv[2]))
