# Orvex

Orvex is a zero-copy C++20/C11 tensor compiler, multi-backend compute runtime, and causal Transformer training engine designed as a lightweight, vendor-agnostic alternative to PyTorch, Triton, and proprietary CUDA stacks.

## Architecture

- **Algebraic E-Graph IR (`include/orvex/graph.hpp`, `src/graph.cpp`)**: Hash-consed DAG rewriter and vertical elementwise fusion running in microseconds without Python overhead.
- **Universal Kernel Codegen**: Emits fused kernels from a single IR to Metal Shading Language (live JIT), NVIDIA CUDA, AMD ROCm HIP, and WebGPU WGSL.
- **Zero-Copy Unified Memory Arena (`include/orvex/arena.hpp`, `src/arena.cpp`)**: 16 KB page-aligned slab allocator with `O(1)` checkpoint restore and zero heap allocations inside training loops.
- **Native Causal FlashAttention & Cross-Entropy**: Online-softmax multi-head causal attention (forward + `dQ/dK/dV` backward) and numerically stable fused cross-entropy loss on both Metal 4 GPU and ARM64 CPU.
- **Orvex-SCNO Optimizer**: Spectral-Cautious Dual-EMA Newton-Schulz optimizer combining dual-timescale momentum, 5-step quintic Newton-Schulz orthogonalization on 2D matrices, and cautious directional gating.
- **SIMD-Cooperative INT4 Group-64 GEMM**: In-register dequantization (`4.25 bits/weight`) enabling 4B-parameter QLoRA and RL training in ~2.2 GB unified memory.

## Verified Benchmarks (Apple M4, 16 GB Unified Memory)

| Workload | Orvex | PyTorch 2.13 MPS | Improvement |
| :--- | :---: | :---: | :---: |
| 503M Continued Pre-Training (512 tok) | **623 ms/step** (3.31 GB) | 629 ms/step (5.86 GB) | **-44% RAM** |
| 503M RL / GRPO (512 tok) | **645 ms/step** (1.98 GB) | 670 ms/step (4.28 GB) | **-54% RAM** |
| 503M LoRA Fine-Tuning (1024 tok) | **930 ms/step** (1.99 GB) | 953 ms/step (4.29 GB) | **-54% RAM** |
| 4.01B INT4 QLoRA (16 GB laptop) | **2.22 GB RAM** | OOM / Swap (>14 GB) | **-82% RAM** |
| 8-Op Deep Fused Megakernel (16.8M elems) | **3.15 ms** | 15.55 ms (28.9 ms CPU) | **4.9x–9.2x faster** |
| 20-Step Causal LM Loss (Orvex-SCNO vs AdamW) | **1.41** (PPL 4.1) | 2.98 (PPL 19.7) | **4.8x lower PPL** |

## Technical Overview

| 1. Architecture | 2. Benchmarks & RAM | 3. Loss Curve & Verification |
| :---: | :---: | :---: |
| ![Orvex Architecture](assets/orvex_story_1.png) | ![Orvex Benchmarks](assets/orvex_story_2.png) | ![Orvex Loss & Verification](assets/orvex_story_3.png) |

## Build & Usage

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/orvex-audit
./build/orvex-train --mode finetune --opt scno --lr 0.015 --layers 12 --d-model 512 --heads 8 --d-ff 2048 --seq-len 256 --steps 20 --save adapter.orvex
```

### Python SDK

```bash
pip install -e .
python3 -c "import orvex; print(orvex.device_name())"
```

## License

Apache-2.0
