# Orvex

Orvex is a C++20 tensor and autograd runtime with a C interface, a NumPy-based Python package and two experimental language model training tools. The examples below target this source checkout. The [published Python package](https://pypi.org/project/orvex-ai/) has its own release history.

## Orvex 0.1.9 GPU tests

The [Arabic test report](https://github.com/Fq-sa/orvex/releases/download/v0.1.9/Orvex_GPU_Comparison_AR.pdf) covers sustained throughput, memory and 30 paired workloads on an Apple M4 with PyTorch 2.13.0 MPS. The [measurement archive](https://github.com/Fq-sa/orvex/releases/download/v0.1.9/Orvex_GPU_Comparison_Evidence.zip) includes raw observations and source. See the [GPU test instructions](https://github.com/Fq-sa/orvex/blob/v0.1.9/benchmarks/GPU_AUDIT.md) for reproduction and measurement limits.

## Build and test

Use a C and C++20 compiler, CMake 3.20 or newer and a POSIX environment. The macOS build uses Accelerate and enables Metal by default. Install Python 3.9+ and NumPy before configuring to register the Python tests.

```bash
python3 -m pip install 'numpy>=1.24'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORVEX_PORTABLE=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure --no-tests=error
./build/orvex-speed
```

For a CPU build on macOS, add `-DORVEX_METAL=OFF` and use a separate build directory. On Linux the CPU backend can load a BLAS library dynamically and has a tiled fallback. The [CI workflow](.github/workflows/ci.yml) defines macOS and Ubuntu jobs. The local measurements below cover one Mac.

## Python and C

Install from source in a virtual environment with `python3 -m pip install .` or use `python3 -m pip install -e .` for development. The build includes the shared library. Reinstall after native changes, or point `ORVEX_LIBRARY` at a specific CMake-built library. CMake builds the command-line tools separately.

```python
import numpy as np
import orvex

x = orvex.Tensor(np.array([[1, 2, 3]], dtype=np.float32), requires_grad=True)
loss = (x * x).sum()
loss.backward()
print(orvex.device_name(), x.grad)  # [[2. 4. 6.]]
```

[Python examples and numerical checks](tests/test_python.py) cover broadcasting, attention, convolutions, gradients, optimizers and nested `no_grad`. The [C header](include/orvex/abi.h) specifies buffer and status conventions. See the [C example](tests/abi.c). The C entry points serialize access to shared workspace. Direct C++ use requires coordination when sharing arenas.

The optional `orvex-update` command pulls `origin/main` with a fast-forward merge, rebuilds, runs CTest and reinstalls an editable Git checkout. In a regular package installation it asks pip to upgrade `orvex-ai`.

## Run a small training example

This Bash example runs locally with the built-in demonstration text. Supply `--data corpus.txt` on each command to train on your own raw bytes. The default vocabulary has 256 entries. The split reserves roughly the final fifth of the file for validation and the log evaluates one window from that split.

```bash
args=(--layers 1 --d-model 32 --heads 4 --d-ff 64 --rank 4 --seq-len 16 --steps 2 --warmup 0)
./build/orvex-train "${args[@]}" --mode cp --save build/base.orvex
./build/orvex-train "${args[@]}" --mode finetune --resume build/base.orvex --save build/tuned.orvex
./build/orvex-train "${args[@]}" --mode rl --resume build/tuned.orvex --group-size 4 --rollout-length 4
```

- `cp` updates the base transformer, embeddings and output head. `finetune` and `rl` update low-rank adapters and the output head. Without a checkpoint the byte model starts from seeded random weights.
- `ORVEX002` checkpoints store architecture information and weights. Resume with the same dimensions and adapter rank. Optimizer state, step number and random generator state restart. Legacy `ORVEX001` files contain only trainable weights. New checkpoints and adapters replace their destinations only after writing succeeds.
- The [GRPO implementation](src/training.hpp) samples successive tokens conditioned on each generated prefix. Reward is the fraction of reference positions matched exactly, up to the rollout limit. The loss combines group-normalized advantages, a clipped policy ratio and a KL penalty against a frozen snapshot. Log ratios are bounded for numerical stability. Identical rewards give zero relative advantage. The CLI reports `updates=0` when the group has no reward difference and no KL correction is needed. This simple reward does not measure writing quality or reasoning.

## Local pretrained models

### Qwen2-style causal LM

Supply a compatible local directory containing `config.json`, `tokenizer.json` and `model.safetensors` or indexed shards. The loader checks the shard index when present and converts F32, F16 or BF16 tensors to FP32. Allow memory for converted and transposed weights. The built-in BPE tokenizer supports byte-level symbols and added tokens. Custom normalization, pre-tokenization and chat templates can produce different results in other tokenizers.

```bash
./build/orvex-train --hf-dir "$HF_DIR" --mode generate --prompt 'The capital of France is' --max-new-tokens 6
./build/orvex-train --hf-dir "$HF_DIR" --mode lora --data corpus.txt --seq-len 8 --steps 2 \
  --rank 2 --save build/adapter.safetensors
./build/orvex-train --hf-dir "$HF_DIR" --mode generate --prompt 'تشرق الشمس من' \
  --rank 2 --resume build/adapter.safetensors --max-new-tokens 6
```

### Qwen3.5-4B text QLoRA

`orvex-qwen35` targets the [Qwen3.5-4B text configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) with 24 gated DeltaNet layers and 8 full-attention layers. It uses an Orvex directory containing `manifest.json` and `weights.orvxq4`. Each group of 64 matrix weights uses 32 packed bytes and one FP16 scale. Other parameters and runtime buffers require additional space. The quantized base stays frozen in all three stages.

To prepare a new directory, set `HF_35_DIR` to local full-precision model shards and config. Skip the weights command if you already have the two Orvex files. The example converter requires the original `tokenizer.json`.

```bash
python3 scripts/prepare_qwen35.py weights "$HF_35_DIR" build/q4
python3 -m pip install tokenizers
for split in cp_train sft_train rl_train; do
  python3 scripts/prepare_qwen35.py examples "$split.jsonl" "build/data/$split.tok" \
    --tokenizer build/q4/tokenizer.json
done
./build/orvex-qwen35 --model-dir build/q4 --data-dir build/data --save-lora build/q35.safetensors \
  --rank 2 --cp-steps 1 --sft-steps 1 --rl-steps 1 --group-size 4 --rollout-length 4
```

Provide one JSON object per line. Use `{"text":"A passage of training text."}` for continued pretraining and `{"prompt":"Two plus two equals","response":" four."}` for SFT or RL. Format chat turns yourself. The converter encodes prompt and response separately without inserting special tokens and requires a new output path.

Each `.tok` line starts with the prompt length, followed by space-separated token IDs for the entire example. CP uses the full sequence. SFT masks prompt targets and includes the first answer token. RL needs a nonempty prompt and reference answer. Set any stage's step count to zero to omit its file. Use `--resume` with the same rank to load adapter weights.

Optional `val_arabic.tok` and `val_english_replay.tok` supply validation records. With `gen_prompts.tok`, the program saves generated IDs alongside the adapter as `.before.tok` and `.after.tok`. Run either CLI with `--help` for options.

## Runtime scope

| Component | Coverage and boundaries |
| --- | --- |
| [Tensor operations](src/tensor.cpp) and [vision](src/vision.cpp) | Reverse-mode differentiation, RoPE, causal attention, cross-entropy, LoRA, AdamW, SCNO, convolutions, pooling and normalization. Backend coverage varies by operation. |
| [Memory](src/arena.cpp) | 16 KiB-aligned slabs and constant-time scratch checkpoint restoration. Apple shared buffers can avoid copies. NumPy, model loading and some device paths still allocate or copy data. |
| [Graph](src/graph.cpp) | A hash-consed DAG with pattern rewrites and elementwise kernel generation. WGSL is an emission target only. |
| [Metal](src/backend_metal.mm) | Apple GPU compute kernels and Metal Performance Shaders. Some model operations still run on the CPU. |
| [CUDA and HIP](src/backend_gpu_ext.cpp) | Experimental runtime loading and kernel compilation through NVRTC or HIPRTC. Selected operations have GPU paths. CPU fallbacks remain, including gradient calculations. Hardware execution was not verified here. |
| [Distributed](src/distributed.cpp) | TCP collectives, manually managed parameter and optimizer shards, and row/column-parallel forward helpers. Tests use multiple ranks on loopback. The training CLIs run in one process. |
| [Model files](src/io.cpp) | Memory-mapped safetensors input, FP32 export and GGUF v2/v3 metadata inspection. GGUF execution is outside this loader. |

## Local verification

Apple M4 with 16 GiB, macOS 27.2.1, Apple Clang 21, Release with portable flags and Metal. [Commands and measured output](benchmarks/results/apple-m4.txt) include warm-ups, sample counts and the model run.

| Timed operation | Samples after one warm-up | Median |
| --- | ---: | ---: |
| 2048 × 2048 matrix product, FP32 | 11 | 7.227 ms |
| 2048 × 2048 matrix product, FP16 | 11 | 6.538 ms |
| 24 residual SwiGLU blocks, FP16, 1024 rows, 302M weights | 7 | 237.002 ms |

The last row times a forward pass only. It excludes attention, backpropagation and optimizer updates. Peak process RSS for the benchmark was 670.656 MiB. No cross-framework speedup was measured.

A separate Qwen3.5-4B run used existing Q4 weights and one local example per split. Rank-2 adapter training completed one step each of CP, SFT and GRPO. Peak process RSS reached 4161.1 MiB, up from 2150.38 MiB at load. All four GRPO samples scored zero. The group produced no optimizer update, so this run excludes the cost of an active GRPO backward pass. Reloading the saved adapter reproduced both validation losses to the four decimals logged. This verifies execution and persistence on a small sample. Model quality, total GPU memory and longer-context requirements remain unmeasured. The weight conversion utility was checked on small inputs. Full conversion from original 4B shards remains unverified.

[English report](paper/Orvex_Verification_EN.pdf) · [التقرير العربي](paper/Orvex_Verification_AR.pdf) · [Historical material and caveats](archive/legacy/README.md)

## License

[Apache-2.0](LICENSE)
