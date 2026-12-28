"""Repeated full-output regression for LayerNorm shared-memory synchronization."""
import csv
import ctypes
import sys
from compare_mps import setup, torch

if __name__ == "__main__":
    lib = ctypes.CDLL(sys.argv[1])
    lib.address.restype = ctypes.c_void_p
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["n", "d", "seed", "rep", "max_abs"])
    for n, d in [(127, 64), (128, 257), (4096, 1024), (513, 4096)]:
        for seed in (19,43,71):
            run, check = setup(lib, "layer", n, d, seed)
            ref = run()
            torch.mps.synchronize()
            for i in range(50):
                if not lib.run_metal():
                    raise RuntimeError("Metal submission failed")
                w.writerow([n, d, seed, i, check(ref)])
