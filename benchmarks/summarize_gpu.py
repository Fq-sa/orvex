"""Validate Metal audit CSV files and produce per-operation latency summaries."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def percentile(values, p):
    return sorted(values)[math.ceil(p * len(values)) - 1]


def load(folder):
    groups = defaultdict(list)
    for mode in ('gemm', 'suite', 'edges', 'soak', 'deep'):
        with (folder / f'{mode}.csv').open() as f:
            for row in csv.DictReader(f):
                key = (row.pop('op'), row.pop('shape'))
                x = {k: float(v) for k, v in row.items()}
                if not all(map(math.isfinite, x.values())) or min(x['gpu_ms'], x['wall_ms'], x['checks']) <= 0:
                    raise ValueError(f'Invalid measurement in {key}')
                groups[key].append(x)
    if len(groups) != 125:
        raise ValueError(f'Expected 125 workload configurations, got {len(groups)}')
    for (op, shape), rows in groups.items():
        seeds = [91] if op == 'soak' else [19, 43, 71]
        n = dict(soak=len(rows), fp16=21, fp32=21, train=1000, deep=11, odd=9, mask=9).get(op, 15)
        offset = int(op == 'train')
        expected = [(s, i + offset) for s in seeds for i in range(n)]
        if [(r['seed'], r['rep']) for r in rows] != expected:
            raise ValueError(f'Missing or duplicate measurement for {op} {shape}')
    return groups


def summarize(folder):
    groups = load(folder)
    failures = 0
    with (folder / 'summary.csv').open('w') as out:
        table = csv.writer(out, lineterminator='\n')
        table.writerow('op shape samples failed gpu_p50_ms gpu_p95_ms gpu_p99_ms gpu_max_ms wall_p50_ms wall_p95_ms max_error limit peak_rss_mib peak_metal_mib'.split())
        for (op, shape), rows in groups.items():
            gpu = [r['gpu_ms'] for r in rows]
            wall = [r['wall_ms'] for r in rows]
            bad = sum(r['abs_max'] > r['limit'] for r in rows)
            failures += bad
            table.writerow([op, shape, len(rows), bad, median(gpu), percentile(gpu, .95),
                            percentile(gpu, .99), max(gpu), median(wall), percentile(wall, .95),
                            max(r['abs_max'] for r in rows), rows[0]['limit'],
                            max(r['rss_mib'] for r in rows), max(r['allocated_mib'] for r in rows)])
    print(len(groups), 'configurations,', sum(map(len, groups.values())), 'samples,', failures, 'failures')
    return int(failures > 0)


if __name__ == '__main__':
    sys.exit(summarize(Path(sys.argv[1])))
