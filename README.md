# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — zero LLVM, zero Python, zero PyTorch, zero manual `malloc`/`free`, built Stdlib-First on Vir v4.0's `os.mmap`, `binary`, `math` (`*F32`), `math.tensor_q8_0`, `thread.pool`, canonical `camelCase` `string`, and Saga `try/throw/revert`.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.202 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.202%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT%20%2B%20FMA-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Compiled with:** `virc 2026.2.202 (self-hosted)` — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle:
>   - `VIRC-ISS-0429` + `STLB-ISS-0101`: Native `@bind(c) extern func f32` ABI + single-precision stdlib `math` (`powF32`, `sinF32`, `cosF32`, `expF32`, `sqrtF32`).
>   - `VIRC-ISS-0430`: `-O3` ARM64 NEON `.4s` auto-vectorization for `f32` saxpy, residual add/sub/mul, scale, RMSNorm weighted scale, and `maxAbs` (`fabs.4s` / `fmaxnm.4s` / `fmaxnmv.4s`).
>   - `VIRC-ISS-0431`: Direct 16-byte `str q16, [x4]` 4×`f32` output microkernel (`native_q80_gemv_4row_f32_out`) for ARM64 Q8_0 4-row `SDOT` GEMV with zero `fcvtl`/`fcvtl2` widening or scratch buffer.
> - **Build from source today:** Release [`v1.3.0`](https://github.com/virgori/vir-llama/releases/tag/v1.3.0) bundles both the prebuilt `vir_llama-macos-arm64` binary **and** the matching **`virc-macos-arm64` (`2026.2.202`) compiler + `vir-stdlib-2026.2.202.tar.gz`** so anyone on Apple Silicon can recompile from source immediately via `--sysroot`.

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.202` in **~187 ms** (`583 KB` Mach-O machine code, zero external ML libraries).

---

## Architecture Highlights

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.7 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **100% Stdlib-First Vir v4.0:**
  - **`os.mmap` + `binary` (`io.binary`):** Zero-copy `mmapReadOnly`, `mmapReader`, `mmapLen`, `BinaryReader`, `decodeF32LeToF64`, `f32BitsToF64Bits` — zero manual `malloc`/`free`, allocating only the mmap regions needed for the active mode.
  - **`math` (`*F32`):** Single-precision `powF32`, `sinF32`, `cosF32`, `expF32`, `sqrtF32` via native `f32` C FFI (`powf`/`sinf`/`cosf`/`expf`/`sqrtf`), giving **100% `EXACT-Q8` bit-exact text parity with `llama2.c` `runq.c`** alongside NEON `.4s` auto-vectorization for RMSNorm, Attention `W·V` saxpy, residual adds, softmax scale, and Q8_0 `maxAbs`.
  - **`math.tensor_q8_0`:** Inline Q8_0 block quantizer (`q80QuantizeF32`) + direct 16-byte `str q16, [x4]` 4-row activation-reusing ARM64 NEON `SDOT` kernel (`q80GemvSdotF32ToF32Rows`, 36-byte `[f32 scale][32 × int8]` blocks), reusing quantized activations across shared Q/K/V and gate/up projections (`19` quantizations/token, matching `runq.c`).
  - **`thread.pool` (`ThreadPool`):** Multi-core dynamic chunk-stealing dispatch using atomic `nextRow` cursors.
  - **`string` (`str.utf8` + `string`):** Canonical `camelCase` `string.equals` / `string.compare` / `string.bytes` with dual-ABI support for both length-bearing strings and OS `argv` C-strings.
  - **Saga `try / throw / revert` (Ch. 12):** Flat, zero-alloc `erx` error propagation and deterministic OS FD/mmap cleanup — zero nested `case` pyramids.
- **Clean prefill vs decode timing:** Starts the decode timer strictly after prompt prefill (`position >= promptCount - 1`) and reports both `prefill` latency and pure decode `tok/s`, with explicit `maxPromptTokens = 512` bounds enforcement.

---

## Benchmarks (Apple M2, CPU-Only)

Measured in one unified run via [`./scripts/benchmark.sh`](scripts/benchmark.sh) (**5 runs per configuration**, **128 tokens**, `stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`, `lowpowermode=0`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.202` vs Apple Clang 21 (`llama2.c` `run.c` & `runq.c`).

To keep comparisons strictly apples-to-apples, **Unquantized Float (`f32` state)** and **Quantized Q8_0 (`GS=32`, `f32` state)** are reported in separate tables below.

### A. Unquantized Floating-Point (100% Exact Parity with `llama2.c` `run.c`)

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `run.c` unmodified) | `clang -O3`, `f32` (1 accumulator, strict IEEE-754) | 1 | `124.39` | `125.12` | `EXACT` |
| Vir (`vir-llama`, zero-LLVM) | `virc 2026.2.202 -O3`, `f64` (4 accumulators) | 1 | `210.61` | `211.92` | `EXACT` |
| C (`llama2.c` `run.c`, 4-way unroll) | `clang -O3`, `f32` (4 accumulators) | 1 | `275.49` | `279.74` | `EXACT` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, zero-copy `f32` NEON `fmla v.4s`** | **1** | **`658.86`** | **`666.22`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **8** | **`726.07`** | **`747.10`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **4** | **`759.18`** | **`766.11`** | **`EXACT`** |
| C (`llama2.c` `run.c`) | `clang -O3 -ffast-math` (NEON `f32x4` FMA) | 1 | `769.70` | `779.14` | `EXACT` |

**Honest engineering breakdown (Float mode):**
- Both `vir-llama` (`f32`) and `run.c` use 4-byte `f32` weights (zero-copy mmap, `load = 0 ms`) and 4-byte `f32` activation state + KV-cache.
- On 1 thread, zero-LLVM Vir (`658.86 tok/s` median, `666.22` peak) is **5.30× faster than unmodified `run.c` (`clang -O3`)**, **2.39× faster than 4-way unrolled C (`clang -O3`)**, and reaches **85.6% of Apple Clang `-O3 -ffast-math` (`769.70 tok/s`)** — reaching **98.6%** at 4T (`759.18 tok/s`) with **100% `EXACT` output parity**. The remaining ~14% 1T gap vs `-ffast-math` is single-row FP32 GEMV register tiling vs Clang's aggressive loop unrolling/scheduling.

### B. Quantized Q8_0 (`int8`, `GS = 32` — Apples-to-Apples vs `llama2.c` `runq.c`)

*(Compared directly against Karpathy's [`runq.c`](https://github.com/karpathy/llama2.c/blob/master/runq.c) using the exact same `GS = 32` Q8_0 block quantization and 4-byte `f32` activation state/KV-cache.)*

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity vs `runq.c` |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `runq.c` unmodified) | `clang -O3`, Q8_0 (`GS=32`) | 1 | `1,154.55` | `1,165.14` | `EXACT-Q8` (Ref) |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3 -ffast-math -mcpu=native` | 1 | `1,233.01` | `1,245.10` | `EXACT-Q8` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, Q8_0 4-row `SDOT` (`str q16`) + `math.*F32`** | **1** | **`1,764.75`** | **`1,786.31`** | **`EXACT-Q8`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **8** | **`1,960.72`** | **`2,029.96`** | **`EXACT-Q8`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.202 -O3`, Q8_0 4-row `SDOT` + `ThreadPool`** | **4** | **`2,007.02`** | **`2,125.84`** | **`EXACT-Q8`** |
| C (`runq.c` + NEON `vdotq_s32` 4-row) | `clang -O3 -mcpu=native` (hand-tuned SIMD) | 1 | `2,116.67` | `2,309.09` | `q8-alt` |

**Honest engineering breakdown (Q8_0 mode):**
- **Zero-LLVM Vir beats unmodified `runq.c` decisively on 1 single thread with `EXACT-Q8` parity:** On 1T, `vir-llama` (`1,764.75 tok/s` median, `1,786.31` peak) beats `runq.c` `clang -O3` (`1,154.55 tok/s`) by **+52.9%**, beats `runq.c` `clang -O3 -ffast-math -mcpu=native` (`1,233.01 tok/s`) by **+43.1%**, and reaches **83.4% of hand-tuned C NEON `vdotq_s32` 4-row (`2,116.67 tok/s`)**.
- **Breaks 2,000 tok/s on multi-core CPU:** `4T` achieves **`2,007.02 tok/s` median (`2,125.84` peak)** and `8T` achieves **`1,960.72 tok/s` median (`2,029.96` peak)** via stdlib `ThreadPool` dynamic chunk-stealing — all with **100% character-for-character `EXACT-Q8` parity** with `runq.c`.
- **Why hand-tuned C NEON `vdotq_s32` (`2,117 tok/s` 1T) is still `~1.20×` faster on 1T:**
  - `q80QuantizeF32` currently auto-vectorizes its `maxAbs` pass (`fabs.4s` / `fmaxnm.4s` / `fmaxnmv.4s`), while its second pass (`scaled -> round -> clamp -> int8`) still executes scalar per lane rather than NEON `fcvtas` + `sqxtn`/`sqxtn2`.
- **Timing transparency:** `vir-llama` reports pure decode `tok/s` (starting strictly after prompt prefill finishes) plus separate `prefill` latency; `run.c`/`runq.c` start at `pos == 1` (for the 5-token `"Once upon a time"` prompt, both measure >96% decode tokens).

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Download `vir_llama-macos-arm64` from [`v1.3.0`](https://github.com/virgori/vir-llama/releases/tag/v1.3.0):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.3.0/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64

# Fast Q8_0 4-row NEON SDOT (~2,007 tok/s on M2 4T, EXACT-Q8 parity with runq.c)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4

# Zero-copy f32 NEON FMA (~759 tok/s on M2 4T, 100% EXACT parity with run.c, 0 ms load)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Option B — Build From Source Using the Bundled `virc 2026.2.202` Compiler (macOS ARM64)

Release [`v1.3.0`](https://github.com/virgori/vir-llama/releases/tag/v1.3.0) includes **`virc-macos-arm64` (`2026.2.202`)** and **`vir-stdlib-2026.2.202.tar.gz`**:

```sh
./scripts/download_stories15m.sh

mkdir -p .virc-sysroot
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.3.0/virc-macos-arm64
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.3.0/vir-stdlib-2026.2.202.tar.gz
chmod +x virc-macos-arm64
tar -xzf vir-stdlib-2026.2.202.tar.gz -C .virc-sysroot

# Compile vir-llama directly to native ARM64 machine code (~187 ms, zero LLVM!)
./virc-macos-arm64 --sysroot .virc-sysroot -O3 src/main.vri -o vir_llama

./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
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

Compiles in `~50 ms` into a standalone native executable.

---

## Architecture

```text
vir-llama/
├── module.list                      # Explicit Vir module registry
├── src/
│   ├── main.vri                     # CLI runner, Saga try/throw/revert, prefill/decode timer
│   ├── model.vri                    # ModelConfig, f32 state & Q8_0 (36B) layout offsets
│   ├── q8_kernel.vri                # Stdlib-First Q8_0 4-row SDOT, NEON f32 FMA & chunk-stealing
│   ├── transformer.vri              # f32 RMSNorm, RoPE, SwiGLU (math.*F32), NEON Attention
│   └── tokenizer.vri                # Zero-copy SentencePiece BPE with 512-token bounds check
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
