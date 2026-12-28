# Orvex GPU audit

The optional instrumented build requires Apple Metal. It records command buffer timestamps after completion and fails on missing Metal, a failed command, invalid timing or an out-of-tolerance check. Build from the source root. The full suite includes a two-minute sustained load. Use AC power, leave ventilation clear and avoid competing GPU workloads.

```sh
set -e
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -DORVEX_METAL=ON -DORVEX_PORTABLE=ON -DORVEX_GPU_AUDIT=ON
cmake --build build/gpu --target orvex-gpu-audit --parallel 4
mkdir run
for mode in soak paced gemm suite deep edges; do
    build/gpu/orvex-gpu-audit "$mode" >"run/$mode.csv" 2>"run/$mode.log"
done
python3 benchmarks/summarize_gpu.py run
```

## Interpretation

Each record is one synchronized command buffer. Warm-ups and setup reference dispatches appear only in the log totals. Identical inputs are intentionally repeated to study jitter. Host reference calculations and initialization are outside the timed interval. Data are deterministic synthetic inputs for the given compiler and standard library. Inputs for the square products vary by one element per repetition. Medians pool seeds. P95 and P99 use nearest rank. P99 equals the maximum with fewer than 100 samples and is then only descriptive.

- `wall_ms` includes encoding, queue delay and synchronization. `gpu_ms` is the Metal GPU end timestamp minus start timestamp. Clock domains differ.
- `allocated_mib` is the device's current allocated size for this process after synchronization. `rss_mib` is peak resident process memory to date. Both can include retained allocations. Do not add them.
- `work` is nominal FLOPs for dense matrix products, including the eight products in each soak batch. Deep counts matrix operations alone. Q4 counts equivalent forward and input-gradient operations. Add uses logical bytes read and written. Train stores mean pre-update cross-entropy. Zero indicates no work estimate.
- `checks` counts numerical comparisons or predicates, including finite-value checks. It does not count independent trials. `abs_max` is their maximum absolute residual with zero for a satisfied predicate. `limit` is an internal tolerance. A train record requires all weights finite and loss finite and nonnegative. Step 1000 must also beat 10% of the first loss.
- Square and soak shapes give the matrix dimension. Odd gives M and the transpose flag mask (1 for A, 2 for B), N=M+4 and K=2M+1. Deep gives layer count and rows. Q4 gives rows and inner width with 1024 outputs. Attention gives sequence length and head width with four heads. Mask gives sequence length and head width is 64. Conv gives image side. CE and GRPO give vocabulary. RMS and RoPE give width. Train gives batch size. Other shapes are element counts.
- Check numerical scope and formulas in `benchmarks/gpu_audit.cpp`. These are hardware-specific engineering checks, with no external baseline, power telemetry, mission data or field certification.

## Paired PyTorch MPS comparison

Use Apple Silicon and a Python environment containing NumPy and PyTorch with MPS support. The December 28, 2026 comparison used PyTorch 2.13.0. Run the following from the source root after the audit. These scripts take no network inputs.

```sh
set -e
cmake --build build/gpu --target orvex-comparison --parallel 4
python3 benchmarks/check_layer_mps.py build/gpu/liborvex-comparison.dylib >run/layer.csv
python3 benchmarks/compare_mps.py build/gpu/liborvex-comparison.dylib --parity >run/parity.csv
python3 benchmarks/compare_mps.py build/gpu/liborvex-comparison.dylib >run/compare.csv
python3 benchmarks/summarize_mps.py run
```

The C++ bridge targets the native Metal kernels and keeps input and output buffers allocated. Benchmark mode is single-threaded. Both paths start in Python, synchronize per submission, and exclude setup, validation and host transfers. The timing includes engine-specific dispatch overhead. PyTorch uses eager execution, preallocated matrix product outputs and its normal allocation strategy for the other operations. PyTorch CPU fallback is disabled. Each framework uses its native resident attention layout. The numeric comparison transposes the PyTorch result back after synchronization.

Each group has three seeded inputs with 5 warm-ups and 21 measured pairs per seed. The first engine alternates per pair. The paired report uses median elapsed application time, not command buffer time. The ratio is PyTorch median divided by Orvex median. The descriptive winner must be faster by a ratio exceeding 1.05 on all three seeds. Mixed results include close timings and inconsistent rankings. These measurements describe specific workloads, not overall framework performance.

- Attention uses causal SDPA with 4 heads. The gradient case includes a fresh forward pass and all three input gradients. The separate parity sweep checks all output and gradient values for 13 widths, 8 sequence lengths and 3 seeds. No parity timing is included in the speed comparison.
- Linear CE uses a square weight matrix, unscaled per-row cross-entropy outputs and the gradient of their mean with respect to the weights. It excludes an optimizer update.
- GELU uses the tanh approximation. SwiGLU uses SiLU times the second input. RMSNorm uses epsilon 1e-6 and LayerNorm uses 1e-5. All comparison data are FP32.
- Raw timings are in milliseconds. Each row of compare.csv includes the maximum absolute difference across the complete compared outputs. A deviation above 2e-4 stops the run. The first column after rep records which engine ran first (0 for Orvex, 1 for PyTorch).
- The GPU revision adds per-row statistics, a tiled attention path for aligned 64-wide heads, a layout probe, a more stable GELU derivative and a bounded per-thread MPS matrix kernel cache. Other head widths and lengths use generic Metal attention. The active path is reported in the diagnostic logs.

## Sustained service and memory

Run the unrestricted soak first. The optional paced trial uses the same FP16 products,
data changes and checks, with a minimum 83.33 ms between submissions (12 batches/s).
An application may call orvex::BatchPacer::wait before submitting work with an
interval suited to its service budget. There is no implicit limit in the backend.
GPU command times exclude admission waits. Report completed batches per 120 s,
including waiting, alongside drift between the first and last floor(N/10) batches.
The 12 Hz trial starts immediately after soak. The separate 15 Hz trial uses a 66.67 ms interval after the other benchmarks.

```sh
build/gpu/orvex-gpu-audit paced15 >run/paced15.csv
clang++ -O2 -std=c++17 -dynamiclib -fobjc-arc -framework Metal -framework Foundation benchmarks/memory_probe.mm -o build/gpu/memory_probe.dylib
python3 benchmarks/memory_mps.py build/gpu run
python3 benchmarks/memory_mps.py --summarize run
```

Memory trials use separate Python processes for each engine, input size and seed.
Both load NumPy, plus only the engine being measured. Take ten paired readings
of Metal currentAllocatedSize and Mach resident_size immediately after synchronization
with outputs live, following five warm-ups. Report the median per process, then the
median across three seeds. RSS includes Python, imports and host staging effects.
rss_growth subtracts RSS after framework import and before workload preparation.
GPU allocation and RSS overlap on unified memory. Neither measures peak memory.

The live column is an additional post-sync diagnostic. Orvex sums buffer payloads
in the comparison bridge including its persistent workspaces. PyTorch reports
torch.mps.current_allocated_memory(). These different accounting scopes should
not be used as a substitute for the common Metal probe. LayerNorm regression
compares every output element to the MPS result over 50 submissions per shape
and seed, covering 4 shapes and 3 seeds.
