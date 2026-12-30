# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — zero LLVM, zero Python, zero PyTorch, zero manual `malloc`/`free`, built Stdlib-First on Vir v4.0's `os.mmap`, `binary`, `math.tensor_q8_0`, and `thread.pool`.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.199 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.199%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT%20%2B%20FMA-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Compiled with:** `virc 2026.2.199 (self-hosted)` — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle (adding `native_load of (f32)`, `-O3` ARM64 NEON `f32x4` FMA auto-vectorization, and 4-row activation-reusing Q8_0 NEON `SDOT` microkernels).
> - **Build from source today:** Release [`v1.2.0`](https://github.com/virgori/vir-llama/releases/tag/v1.2.0) bundles both the prebuilt `vir_llama-macos-arm64` binary **and** the matching **`virc-macos-arm64` (`2026.2.199`) compiler + `vir-stdlib-2026.2.199.tar.gz`** so anyone on Apple Silicon can recompile from source immediately via `--sysroot`.

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.199` in **~192 ms** (`599 KB` Mach-O binary, zero external ML libraries).

---

## Architecture Highlights

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.6 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **100% Stdlib-First Vir v4.0:**
  - **`os.mmap` + `binary` (`io.binary`):** Zero-copy `mmapReadOnly`, `mmapReader`, `BinaryReader`, `decodeF32LeToF64`, `f32BitsToF64Bits` — zero manual `malloc`/`free`.
  - **`math.tensor_q8_0`:** Uses Vir's canonical 4-row activation-reusing ARM64 NEON `SDOT` kernel (`q80GemvSdotF32Rows`, 36-byte `[f32 scale][32 × int8]` blocks) with automatic portable fallback on x86-64.
  - **`thread.pool` (`ThreadPool`):** Multi-core dynamic chunk-stealing dispatch using atomic `nextRow` cursors (eliminating Apple Silicon P-core / E-core straggler stalls).
- **Zero-copy `f32` NEON FMA mode (`f32`):** Streams `stories15M.bin` directly from `mmapReadOnly` with **`load = 0 ms`** and `-O3` auto-vectorized ARM64 NEON `fmla v.4s` (`16 floats/iter`) — **100% character-exact parity** (`EXACT`) with `llama2.c` `run.c`.
- **Fast Q8_0 4-row NEON `SDOT` mode (`q8`):** **100% character-exact parity** (`EXACT-Q8`) with `llama2.c` `runq.c` (`GS=32`), surpassing unmodified `runq.c` (`clang -O3` and `clang -O3 -ffast-math -mcpu=native`) on a single thread.

---

## Benchmarks (Apple M2, CPU-Only)

Measured in one unified run via [`./scripts/benchmark.sh`](scripts/benchmark.sh) (**5 runs per configuration**, **128 tokens**, `stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`, `lowpowermode=0`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.199` vs Apple Clang 21 (`llama2.c` `run.c` & `runq.c`).

To keep comparisons strictly apples-to-apples, **Unquantized Float** and **Quantized Q8_0 (`GS=32`)** are reported in separate tables below.

### A. Unquantized Floating-Point (100% Exact Parity with `llama2.c` `run.c`)

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `run.c` unmodified) | `clang -O3`, `f32` (1 accumulator, strict IEEE-754) | 1 | `122.59` | `122.94` | `EXACT` |
| Vir (`vir-llama`, zero-LLVM) | `virc 2026.2.199 -O3`, `f64` (4 accumulators) | 1 | `206.14` | `207.31` | `EXACT` |
| C (`llama2.c` `run.c`, 4-way unroll) | `clang -O3`, `f32` (4 accumulators) | 1 | `274.89` | `276.69` | `EXACT` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON `fmla v.4s`** | **1** | **`640.39`** | **`644.33`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **8** | **`686.81`** | **`698.70`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **4** | **`705.91`** | **`708.70`** | **`EXACT`** |
| C (`llama2.c` `run.c`) | `clang -O3 -ffast-math` (NEON `f32x4` FMA) | 1 | `729.89` | `729.89` | `EXACT` |

**Honest engineering breakdown (Float mode):**
- Zero-LLVM `vir-llama` (`f32`, 1T) jumped **3.8×** over `virc 2026.2.193` (`168.14` → **`640.39 tok/s`**), running **5.22× faster than unmodified `run.c` (`clang -O3`)**, **2.33× faster than 4-way unrolled C (`clang -O3`)**, and reaching **87.7% of Apple Clang `-O3 -ffast-math` (`729.89 tok/s`)** on 1 thread (**96.7%** at 4T: `705.91 tok/s`) — with **`load = 0 ms`** zero-copy mmap.
- Remaining 1T gap vs Clang `-O3 -ffast-math` (`~12%`): `vir-llama` still executes non-matmul ops (RMSNorm, RoPE `pow`/`sin`/`cos`, Attention, SwiGLU) in `f64` and packs `x` from `f64` to `f32` before each GEMV.

### B. Quantized Q8_0 (`int8`, `GS = 32` — Apples-to-Apples vs `llama2.c` `runq.c`)

*(Compared directly against Karpathy's [`runq.c`](https://github.com/karpathy/llama2.c/blob/master/runq.c) using the exact same `GS = 32` Q8_0 block quantization — not against FP32 `run.c` above.)*

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity vs `runq.c` |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `runq.c` unmodified) | `clang -O3`, Q8_0 (`GS=32`) | 1 | `1,144.14` | `1,144.14` | `EXACT-Q8` (Ref) |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3 -ffast-math -mcpu=native` | 1 | `1,233.01` | `1,245.10` | `EXACT-Q8` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 (36B) 4-row NEON `SDOT`** | **1** | **`1,285.53`** | **`1,314.77`** | **`EXACT-Q8`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **8** | **`1,369.45`** | **`1,384.69`** | **`EXACT-Q8`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.199 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **4** | **`1,390.70`** | **`1,401.86`** | **`EXACT-Q8`** |
| C (`runq.c` + NEON `vdotq_s32` 4-row) | `clang -O3 -mcpu=native` (hand-tuned SIMD) | 1 | `2,228.07` | `2,228.07` | `q8-alt` |

**Honest engineering breakdown (Q8_0 mode):**
- **Zero-LLVM Vir beats unmodified `runq.c` on 1 single thread:** On 1T, `vir-llama` (`1,285.53 tok/s` median, `1,314.77` peak) beats both `runq.c` `clang -O3` (`1,144.14 tok/s`, **+12.4%**) and `runq.c` `clang -O3 -ffast-math -mcpu=native` (`1,233.01 tok/s`, **+4.3%**) with **100% character-identical `EXACT-Q8` output**.
- **Heterogeneous Apple Silicon scaling fixed:** Switching from static equal partitioning to atomic dynamic chunk-stealing (`ThreadPool`) lifted `8T` from `401 tok/s` (`v1.1.0`) → **`1,369.45 tok/s`** (`+3.4×`), tracking `4T` (`1,390.70 tok/s`) without E-core stalls.
- **Why hand-tuned C NEON `vdotq_s32` (`2,228 tok/s`, `q8-alt`) is still `1.73×` faster on 1T:** With 4-row SDOT making GEMV super fast (~25 ms across all 127 tokens for `wcls`), over half of `vir-llama`'s remaining runtime is spent in `f64` non-matmul layers (RoPE `pow`/`sin`/`cos`, Attention, RMSNorm, SwiGLU, and `f64` activation quantization), whereas `runq.c` executes every layer in `f32` (`powf`/`sinf`/`cosf`).
- **Startup quantization cost:** Quantizing `stories15M.bin` directly from zero-copy `mmapReadOnly` `f32` into 36-byte Q8_0 blocks takes ~`230 ms` once at startup (excluded from `tok/s`, matching `llama2.c`).

---

## Live Sample Output

**Zero-copy `f32` NEON FMA mode (100% character-identical to `llama2.c` `run.c`, `load=0 ms`):**

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again
achieved tok/s: 705.910 (127 tokens in 179909 us, mode=f32_neon_fma, threads=4, load=0 ms)
```

**Fast `q8` 4-row NEON `SDOT` mode (100% character-identical to `llama2.c` `runq.c`):**

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily's mommy came outside and said, "Lily, it's time to come inside. The sun is going to sleep now." Lily didn't want to go inside yet. She wanted to play with the ball.
But then, Lily's mommy said, "Lily, it's time to come inside now. You
achieved tok/s: 1390.700 (127 tokens in 91321 us, mode=q8_neon_sdot_4row, threads=4, load=231 ms)
```

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Download `vir_llama-macos-arm64` from [`v1.2.0`](https://github.com/virgori/vir-llama/releases/tag/v1.2.0):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.0/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64

# Fast Q8_0 4-row NEON SDOT (100% EXACT-Q8 parity with runq.c)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4

# Zero-copy f32 NEON FMA (100% EXACT parity with run.c, 0 ms load)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Option B — Build From Source Using the Bundled `virc 2026.2.199` Compiler (macOS ARM64)

Release [`v1.2.0`](https://github.com/virgori/vir-llama/releases/tag/v1.2.0) includes the exact self-hosted **`virc-macos-arm64` (`2026.2.199`)** compiler binary and **`vir-stdlib-2026.2.199.tar.gz`**:

```sh
./scripts/download_stories15m.sh

# Download bundled virc 2026.2.199 + stdlib
mkdir -p .virc-sysroot
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.0/virc-macos-arm64
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.2.0/vir-stdlib-2026.2.199.tar.gz
chmod +x virc-macos-arm64
tar -xzf vir-stdlib-2026.2.199.tar.gz -C .virc-sysroot

# Compile vir-llama directly to native ARM64 machine code (~190 ms, zero LLVM!)
./virc-macos-arm64 --sysroot .virc-sysroot -O3 src/main.vri -o vir_llama

./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Reproduce the Full Benchmark vs `llama2.c`

```sh
VIRC="./virc-macos-arm64 --sysroot .virc-sysroot" ./scripts/benchmark.sh
```

*(Or with a locally installed `virc >= 2026.2.199`: `./scripts/benchmark.sh`.)*

---

## Bonus: Zero-Download Native Vir v4.0 Tensor Demo

Test Vir's **first-class language primitives** (`arena:`, `tensor[f32; ...]`, `**` matmul, `><` hardware FMA, `quantize(..., bits: 8|4)`, and `infer:`) without downloading any checkpoint:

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
│   ├── main.vri                     # CLI runner, os.mmap + binary + string + thread.pool
│   ├── model.vri                    # ModelConfig, Q8_0 (36B) / FP32 / FP64 layout offsets
│   ├── q8_kernel.vri                # Stdlib-First Q8_0 4-row SDOT, NEON f32 FMA & chunk-stealing
│   ├── transformer.vri              # RMSNorm, RoPE, Multi-Head Attention, KV-Cache, SwiGLU
│   └── tokenizer.vri                # Zero-copy SentencePiece BPE via binary.BinaryReader
├── examples/
│   └── native_tensor_ai_cpu.vri     # Zero-download Vir v4.0 native tensor/FMA/quantize demo
└── scripts/
    ├── download_stories15m.sh       # Fetch stories15M.bin + tokenizer.bin
    └── benchmark.sh                 # Fair apples-to-apples Vir vs llama2.c benchmark harness
```

### Q8_0 Compact Block Format (`36 bytes / 32 weights`)

```text
┌──────────────────────────┬────────────────────────────────────────┐
│  f32 scale (4 bytes)     │  32 × signed int8 weights (32 bytes)   │
└──────────────────────────┴────────────────────────────────────────┘
         └─ 4-row activation-reusing ARM64 NEON SDOT via
            `math.tensor_q8_0.q80GemvSdotF32Rows`
```

---

## Related Projects

- **[virgori/Vir-lang](https://github.com/virgori/Vir-lang)** — The Vir programming language, zero-LLVM self-hosted compiler (`virc`), native LSP (`vir-lsp`), canonical `io.binary` & `math.tensor_q8_0` stdlib, and Lean 4 memory soundness proof.
- **[karpathy/llama2.c](https://github.com/karpathy/llama2.c)** — Reference C implementation and `stories15M.bin` checkpoint format.

## License

MIT — see [LICENSE](LICENSE).
