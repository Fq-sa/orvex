---
license: apache-2.0
language:
  - en
tags:
  - cpp
  - metal
  - cuda
  - rocm
  - flash-attention
  - grpo
  - int4
  - tensor-compiler
  - llm-training
---

# Orvex v0.1.7

Orvex (`orvex-ai` on PyPI) is a GPU-first, zero-copy C++20/C11 tensor compiler, multi-backend GPU execution runtime, and causal Transformer / Hybrid Gated DeltaNet training engine.

- **PyPI**: `pip install orvex-ai`
- **Scientific Paper (Zenodo DOI)**: https://doi.org/10.5281/zenodo.25460680

## Architecture

- **Algebraic E-Graph IR (`include/orvex/graph.hpp`, `src/graph.cpp`)**: Hash-consed DAG rewriter and vertical elementwise fusion running in microseconds without Python overhead.
- **Universal Kernel Compiler & Dynamic GPU Execution (`src/backend_metal.mm`, `src/backend_gpu_ext.cpp`)**: Emits and executes fused kernels across **Apple Metal 4**, **NVIDIA CUDA (Driver API + NVRTC JIT)**, **AMD ROCm HIP (HIP Runtime + HIPRTC JIT)**, and **ARM64 NEON/AMX**.
- **Zero-Copy Unified Memory Arena (`include/orvex/arena.hpp`, `src/arena.cpp`)**: 16 KB page-aligned slab allocator with `O(1)` checkpoint restore and zero heap allocations inside training loops.
- **RoPE + Causal FlashAttention + Fused Cross-Entropy**: Online-softmax multi-head causal attention (forward + `dQ/dK/dV` backward), Rotary Positional Embeddings (forward + backward), and numerically stable cross-entropy loss.
- **Real GRPO Reinforcement Learning (`grpo_loss`)**: Group rollouts, group-relative advantage normalization, PPO/GRPO clipped surrogate objective, and Schulman unbiased KL divergence penalty against a frozen reference policy.
- **Orvex-SCNO Optimizer**: Spectral-Cautious Dual-EMA Newton-Schulz optimizer combining dual-timescale momentum, 5-step quintic Newton-Schulz orthogonalization on 2D matrices, cautious directional gating, and Cosine LR scheduling.
- **Native Zero-Cast FP16 + Fused GateUp/Split-SwiGLU + GPU RoPE**: Eliminates per-matmul FP32/FP16 casts and mid-layer CPU round-trips, delivering **2,170 tok/s** (2.02x faster than PyTorch MPS) at **0.63 GB RAM**.
- **SIMD-Cooperative INT4 Group-64 GEMM**: In-register dequantization (`4.25 bits/weight`) enabling 4B-parameter QLoRA and RL training in ~2.2 GB unified memory.
- **Native Hugging Face Pretrained Loader (`include/orvex/hf_loader.hpp`, `src/hf_loader.cpp`)**: Loads `config.json`, BPE `tokenizer.json` (with greedy merge encoding/decoding), and single or sharded `.safetensors` (`F32`/`F16`/`BF16`) plus `GGUF` v2/v3 inspection.
- **Native Qwen3.5-4B Hybrid Gated DeltaNet + INT4 QLoRA (`include/orvex/qwen35.hpp`, `src/qwen35.cpp`)**: Full Metal GPU forward and complete backward (`dQ/dK/dV/dZ/da/db`) for 24 Gated DeltaNet linear-attention layers + 8 Full Attention layers with assistant-only SFT masking and real group-rollout GRPO.
- **Distributed TCP Ring-AllReduce, FSDP ZeRO-3 & Tensor Parallelism (`include/orvex/distributed.hpp`, `src/distributed.cpp`)**: Multi-process and multi-node (`init_multinode`) gradient synchronization (`all_reduce_avg`, `all_gather`, `reduce_scatter_avg`, `broadcast`, `barrier`) with zero external MPI/NCCL build dependencies.
- **GPU-Backed Multimodal Operators (`include/orvex/vision.hpp`, `src/vision.cpp`)**: Metal GPU forward & backward autograd for `conv2d`, `layer_norm`, `gelu`, `relu`, plus CPU fallback for `conv1d`, `group_norm`, and `avg_pool2d`.

## Verified Benchmarks (Apple M4, 16 GB Unified Memory)

| Workload | Orvex | Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| 503M Continued Pre-Training (512 tok) | **623 ms/step** (3.31 GB) | PyTorch MPS: 629 ms (5.86 GB) | **-44% RAM** |
| 503M RL / GRPO (512 tok) | **645 ms/step** (1.98 GB) | PyTorch MPS: 670 ms (4.28 GB) | **-54% RAM** |
| 24-Layer Fused-GateUp FP16-Native (1024 tok) | **472 ms/step** (2,170 tok/s, 0.63 GB) | PyTorch MPS FP32: 953 ms (4.29 GB) | **2.02x faster, -85% RAM** |
| 503M LoRA Fine-Tuning FP32 (1024 tok) | **930 ms/step** (1.99 GB) | PyTorch MPS: 953 ms (4.29 GB) | **-54% RAM** |
| 4.01B INT4 QLoRA (16 GB laptop) | **2.22 GB RAM** | PyTorch FP16/32: OOM (>14 GB) | **-82% RAM** |
| 8-Op Deep Fused Megakernel (16.8M elems) | **3.15 ms** | PyTorch: 15.55 ms MPS / 28.9 ms CPU | **4.9x–9.2x faster** |
| 1,000-Step Causal LM Loss (Orvex-SCNO vs AdamW) | **0.10** (Cosine LR, 118 MB RAM) | AdamW: 0.53 (Cosine LR) | **5.2x lower loss** |
| 40-Step GRPO RL (Group=4, KL=0.04) | **Reward 0.25 → 0.68** | Frozen Ref: 0.25 | **+168% reward** |

## Technical Overview

| 1. Architecture | 2. Benchmarks & RAM | 3. 1,000-Step Loss & Audit | 4. v0.1.2 Multimodal & Distributed |
| :---: | :---: | :---: | :---: |
| ![Orvex Architecture](assets/orvex_story_1.png) | ![Orvex Benchmarks](assets/orvex_story_2.png) | ![Orvex Loss & Verification](assets/orvex_story_3.png) | ![Orvex v0.1.2 Release](assets/orvex_story_4.png) |

## Build & Usage

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/orvex-audit

# Supervised Fine-Tuning / Continued Pre-Training (with RoPE + Cosine LR + Train/Val Split)
./build/orvex-train --mode finetune --opt scno --lr 0.004 --steps 1000 --warmup 50 --save model.orvex

# Real GRPO Reinforcement Learning (Group Rollouts + Clipped Surrogate + KL Penalty)
./build/orvex-train --mode rl --opt scno --lr 0.008 --group-size 4 --kl-coef 0.04 --steps 40 --resume model.orvex
```

### Python Autograd SDK & Self-Update

```bash
pip install -e .
python3 -c "import orvex, numpy as np; x = orvex.Tensor(np.ones((4,8), np.float32), requires_grad=True); print(orvex.device_name(), x.shape)"

# Update Orvex to the latest release and auto-verify
./scripts/orvex-update
# or after pip install -e .:
orvex-update
```

## License

Apache-2.0
