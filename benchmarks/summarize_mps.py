"""Summarize paired MPS timings, independently of the Metal timestamp audit."""
import csv
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path


def summarize(folder):
    groups = defaultdict(list)
    with (folder / "compare.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["op"], int(row["n"]), int(row["d"])].append(row)
    if len(groups) != 30:
        raise ValueError("Incomplete MPS comparison")
    with (folder / "comparison-summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("op n d orvex_p50 torch_p50 orvex_p95 torch_p95 torch_over_orvex "
                         "min_seed_ratio max_seed_ratio winner max_abs").split())
        for key, rows in groups.items():
            seeds = [19, 43, 71]
            if [(int(r["seed"]), int(r["rep"])) for r in rows] != [(s, i) for s in seeds for i in range(21)]:
                raise ValueError("Unexpected pairs")
            a, b, error = [[float(r[k]) for r in rows] for k in ("orvex_ms", "torch_ms", "max_abs")]
            if not all(map(math.isfinite, a + b + error)) or min(a+b) <= 0 or max(error) > 2e-4:
                raise ValueError("Invalid output or latency")
            ratios = [stats.median(b[i:i+21]) / stats.median(a[i:i+21]) for i in (0, 21, 42)]
            winner = "Orvex" if min(ratios) > 1.05 else "PyTorch" if max(ratios) < 1/1.05 else "mixed"
            writer.writerow([*key, stats.median(a), stats.median(b), sorted(a)[59], sorted(b)[59],
                             stats.median(b)/stats.median(a), min(ratios), max(ratios), winner, max(error)])
    with (folder / "parity.csv").open() as f:
        rows = list(csv.DictReader(f))
        errors = [float(r["max_abs"]) for r in rows]
        if len(rows) != 312 or not all(math.isfinite(x) and x <= 2e-4 for x in errors):
            raise ValueError("Attention parity failed")
        print("Attention parity", len(rows), "cases, max error", max(errors))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
