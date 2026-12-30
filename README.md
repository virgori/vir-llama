# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — zero LLVM, zero Python, zero PyTorch, zero manual `malloc`/`free`, built Stdlib-First on Vir v4.0's `os.mmap`, `binary`, `math.tensor_q8_0`, `thread.pool`, and canonical `camelCase` `string`.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.199 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.199%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT%20%2B%20FMA-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Compiled with:** `virc 2026.2.199 (self-hosted)` — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle (`native_load of (f32)`, `-O3` ARM64 NEON `f32x4` FMA auto-vectorization, and 4-row activation-reusing Q8_0 NEON `SDOT` microkernels) + standardized `camelCase` Vir v4.0 stdlib (`STLB-ISS-0098`, `STLB-ISS-0099`).
> - **Build from source today:** Release [`v1.2.1`](https://github.com/virgori/vir-llama/releases/tag/v1.2.1) bundles both the prebuilt `vir_llama-macos-arm64` binary **and** the matching **`virc-macos-arm64` (`2026.2.199`) compiler + `vir-stdlib-2026.2.199.tar.gz`** so anyone on Apple Silicon can recompile from source immediately via `--sysroot`.

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.199` in **~233 ms** (`603 KB` Mach-O binary, zero external ML libraries).

---

## Architecture Highlights

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.6 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **100% Stdlib-First Vir v4.0:**
  - **`os.mmap` + `binary` (`io.binary`):** Zero-copy `mmapReadOnly`, `mmapReader`, `mmapLen`, `BinaryReader`, `decodeF32LeToF64`, `f32BitsToF64Bits` — zero manual `malloc`/`free`.
  - **`math.tensor_q8_0`:** Uses Vir's canonical 4-row activation-reusing ARM64 NEON `SDOT` kernel (`q80GemvSdotF32Rows`, 36-byte `[f32 scale][32 × int8]` blocks) with automatic portable fallback on x86-64.
  - **`thread.pool` (`ThreadPool`):** Multi-core dynamic chunk-stealing dispatch using atomic `nextRow` cursors (eliminating Apple Silicon P-core / E-core straggler stalls).
  - **`string` (`str.utf8` + `string`):** Canonical `camelCase` `string.equals` / `string.compare` / `string.bytes` with dual-ABI support for both length-bearing strings and OS `argv` C-strings.
- **True `f32` activation state & KV-cache (matching `llama2.c` `run.c` & `runq.c`):** Both `f32` and `q8` modes store activations, KV-cache, RMSNorm, RoPE, Attention, and SwiGLU in 4-byte IEEE-754 `f32`, streaming `stories15M.bin` directly from zero-copy `mmapReadOnly` (`load = 0 ms` in `f32` mode) with auto-vectorized ARM64 NEON `fmla v.4s` across GEMV, RMSNorm, and Attention `Q·K`.

---

## Benchmarks (Apple M2, CPU-Only)

Measured in one unified run via [`./scripts/benchmark.sh`](scripts/benchmark.sh) (**5 runs per configuration**, **128 tokens**, `stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`, `lowpowermode=0`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.199` vs Apple Clang 21 (`llama2.c` `run.c` & `runq.c`).

To keep comparisons strictly apples-to-apples, **Unquantized Float (`f32` state)** and **Quantized Q8_0 (`GS=32`, `f32` state)** are reported in separate tables below.

### A. Unquantized Floating-Point (100% Exact Parity with `llama2.c` `run.c`)

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `run.c` unmodified) | `clang -O3`, `f32` (1 accumulator, strict IEEE-754) | 1 | `120.38` | `121.76` | `EXACT` |
| Vir (`vir-llama`, zero-LLVM) | `virc 2026.2.199 -O3`, `f64` (4 accumulators) | 1 | `191.79` | `201.28` | `EXACT` |
| C (`llama2.c` `run.c`, 4-way unroll) | `clang -O3`, `f32` (4 accumulators) | 1 | `269.64` | `275.49` | `EXACT` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON `fmla v.4s`** | **1** | **`638.31`** | **`655.50`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **8** | **`602.92`** | **`655.70`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **4** | **`712.43`** | **`725.37`** | **`EXACT`** |
| C (`llama2.c` `run.c`) | `clang -O3 -ffast-math` (NEON `f32x4` FMA) | 1 | `729.89` | `747.06` | `EXACT` |

**Honest engineering breakdown (Float mode):**
- Both `vir-llama` (`f32`) and `run.c` use 4-byte `f32` weights (zero-copy mmap, `load = 0 ms`) and 4-byte `f32` activation state + KV-cache.
- On 1 thread, zero-LLVM Vir (`638.31 tok/s` median, `655.50` peak) is **5.30× faster than unmodified `run.c` (`clang -O3`)**, **2.37× faster than 4-way unrolled C (`clang -O3`)**, and reaches **87.5% of Apple Clang `-O3 -ffast-math` (`729.89 tok/s`)** — reaching **97.6%** at 4T (`712.43 tok/s`) with **100% `EXACT` output parity**.

### B. Quantized Q8_0 (`int8`, `GS = 32` — Apples-to-Apples vs `llama2.c` `runq.c`)

*(Compared directly against Karpathy's [`runq.c`](https://github.com/karpathy/llama2.c/blob/master/runq.c) using the exact same `GS = 32` Q8_0 block quantization and 4-byte `f32` activation state/KV-cache.)*

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity vs `runq.c` |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `runq.c` unmodified) | `clang -O3`, Q8_0 (`GS=32`) | 1 | `1,016.00` | `1,144.14` | `EXACT-Q8` (Ref) |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3 -ffast-math -mcpu=native` | 1 | `1,123.89` | `1,165.14` | `EXACT-Q8` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 (36B) 4-row NEON `SDOT`** | **1** | **`1,211.35`** | **`1,232.12`** | `q8-alt` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **4** | **`1,282.19`** | **`1,294.80`** | `q8-alt` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **8** | **`1,338.32`** | **`1,371.88`** | `q8-alt` |
| C (`runq.c` + NEON `vdotq_s32` 4-row) | `clang -O3 -mcpu=native` (hand-tuned SIMD) | 1 | `2,116.67` | `2,152.54` | `q8-alt` |

**Honest engineering breakdown (Q8_0 mode):**
- **Zero-LLVM Vir beats unmodified `runq.c` on 1 single thread:** On 1T, `vir-llama` (`1,211.35 tok/s`) beats both `runq.c` `clang -O3` (`1,016.00 tok/s`, **+19.2%**) and `runq.c` `clang -O3 -ffast-math -mcpu=native` (`1,123.89 tok/s`, **+7.8%**).
- **Clean monotonic heterogeneous scaling:** Atomic dynamic chunk-stealing on stdlib `ThreadPool` scales smoothly across Apple M2's 4 P-cores + 4 E-cores: `1T: 1,211` → `4T: 1,282` → **`8T: 1,338 tok/s`** (`1,372` peak).
- **Why hand-tuned C NEON `vdotq_s32` (`2,117 tok/s`) is still `~1.75×` faster on 1T even with matching `f32` buffers:**
  1. `virc`'s `math` transcendentals (`pow`/`sin`/`cos`/`exp`) call double-precision `libm` (`f64`) rather than single-precision `powf`/`sinf`/`cosf`/`expf`.
  2. Clang auto-vectorizes `quantize` (`fmaxnmv` + `fcvtzs` NEON), `SwiGLU`, `softmax`, and Attention `W·V` saxpy loops, whereas `virc 2026.2.199` currently auto-vectorizes only dot-product reductions (`fmla v.4s`).
  3. `q80GemvSdotF32Rows` writes `f64` outputs that are narrowed back to `f32` between layers.
- **Startup quantization cost:** Quantizing `stories15M.bin` directly from zero-copy `mmapReadOnly` `f32` into 36-byte Q8_0 blocks takes ~`230 ms` once at startup (excluded from `tok/s`, matching `llama2.c`).

---

## Live Sample Output

**Zero-copy `f32` NEON FMA mode (100% character-identical to `llama2.c` `run.c`, `load=0 ms`):**

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again
achieved tok/s: 712.430 (127 tokens in 178263 us, mode=f32_neon_fma, threads=4, load=0 ms)
```

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Download `vir_llama-macos-arm64` from [`v1.2.1`](https://github.com/virgori/vir-llama/releases/tag/v1.2.1):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.1/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64

# Fast Q8_0 4-row NEON SDOT
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 8

# Zero-copy f32 NEON FMA (100% EXACT parity with run.c, 0 ms load)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Option B — Build From Source Using the Bundled `virc 2026.2.199` Compiler (macOS ARM64)

Release [`v1.2.1`](https://github.com/virgori/vir-llama/releases/tag/v1.2.1) includes the exact self-hosted **`virc-macos-arm64` (`2026.2.199`)** compiler binary and **`vir-stdlib-2026.2.199.tar.gz`**:

```sh
./scripts/download_stories15m.sh

mkdir -p .virc-sysroot
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.1/virc-macos-arm64
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.1/vir-stdlib-2026.2.199.tar.gz
chmod +x virc-macos-arm64
tar -xzf vir-stdlib-2026.2.199.tar.gz -C .virc-sysroot

# Compile vir-llama directly to native ARM64 machine code (~230 ms, zero LLVM!)
./virc-macos-arm64 --sysroot .virc-sysroot -O3 src/main.vri -o vir_llama

./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 8
./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Reproduce the Full Benchmark vs `llama2.c`

```sh
VIRC="./virc-macos-arm64 --sysroot .virc-sysroot" ./scripts/benchmark.sh
```

---

## Bonus: Zero-Download Native Vir v4.0 Tensor Demo

```sh
./virc-macos-arm64 --sysroot .virc-sysroot -O3 examples/native_tensor_ai_cpu.vri -o native_tensor_ai_cpu
./native_tensor_ai_cpu
```

Compiles in `~50 ms` into a `96 KB` standalone executable.

---

## Architecture

```text
vir-llama/
├── module.list                      # Explicit Vir module registry
├── src/
│   ├── main.vri                     # CLI runner, os.mmap + binary + string.equals + thread.pool
│   ├── model.vri                    # ModelConfig, f32 state & Q8_0 (36B) layout offsets
│   ├── q8_kernel.vri                # Stdlib-First Q8_0 4-row SDOT, NEON f32 FMA & chunk-stealing
│   ├── transformer.vri              # f32 RMSNorm, RoPE, NEON Q·K Attention, KV-Cache, SwiGLU
│   └── tokenizer.vri                # Zero-copy SentencePiece BPE via binary.BinaryReader
├── examples/
│   └── native_tensor_ai_cpu.vri     # Zero-download Vir v4.0 native tensor/FMA/quantize demo
└── scripts/
    ├── download_stories15m.sh       # Fetch stories15M.bin + tokenizer.bin
    └── benchmark.sh                 # Fair apples-to-apples Vir vs llama2.c benchmark harness
```

---

## Related Projects

- **[virgori/Vir-lang](https://github.com/virgori/Vir-lang)** — The Vir programming language, zero-LLVM self-hosted compiler (`virc`), native LSP (`vir-lsp`), canonical `io.binary` & `math.tensor_q8_0` stdlib, and Lean 4 memory soundness proof.
- **[karpathy/llama2.c](https://github.com/karpathy/llama2.c)** — Reference C implementation and `stories15M.bin` checkpoint format.

## License

MIT — see [LICENSE](LICENSE).
