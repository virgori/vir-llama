# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — zero LLVM, zero Python, zero PyTorch, zero manual `malloc`/`free`, built Stdlib-First on Vir v4.0's `os.mmap`, `binary`, `math` (`*F32`), `math.tensor_q8_0` (32B-aligned SoA SDOT + NEON quantizer), `thread.pool`, canonical `camelCase` `string`, and Saga `try/throw/revert`.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.206 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.206%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT%20%2B%20FMA-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Compiled with:** `virc 2026.2.206 (self-hosted)` — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle:
>   - `VIRC-ISS-0432`: Paired 32-byte `ldp q, q` / `stp q, q` ARM64 vector load/store encoding in `MIR_INTR_VEC_DOT_F32` and `vec_f32` loops (reducing 16-`f32` dot inner loop from 18 → 10 instructions).
>   - `VIRC-ISS-0433`: 32-byte-aligned Structure-of-Arrays (SoA) Q8_0 4-row ARM64 `SDOT` GEMV (`q80GemvSdotSoaF32ToF32Rows`) + branchless single-pass NEON `fcvtas.4s` / `sqxtn` / `sqxtn2` / `smax.16b` block quantizer (`q80QuantizeF32Soa`), cutting model quantization load time **15.7×** (`94 ms → 6 ms`).
>   - `VIRC-ISS-0434`: Replaced chained `ld1.s {v3}[0..3]` partial-register inserts in the SoA 4-row `SDOT` loop with 4 independent `ldr s` + parallel `zip1` ops (**2.48×** faster on `32000×288` classifier GEMV, pushing Q8_0 1T from `1,765 → 2,105 tok/s` and 4T to **`2,485 tok/s` median / `2,530 tok/s` peak**).
>   - `VIRC-ISS-0435`: Pass 8 borrow-checker partial-move precision (disjoint sibling field reads/borrows + ancestor-assignment descendant revival).
> - **Build from source today:** Release [`v1.4.0`](https://github.com/virgori/vir-llama/releases/tag/v1.4.0) bundles both the prebuilt `vir_llama-macos-arm64` binary **and** the matching **`virc-macos-arm64` (`2026.2.206`) compiler + `vir-stdlib-2026.2.206.tar.gz`** so anyone on Apple Silicon can recompile from source immediately via `--sysroot`.

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.206` in **~273 ms** (`586 KB` Mach-O machine code, zero external ML libraries).

---

## Architecture Highlights

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.8 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **100% Stdlib-First Vir v4.0:**
  - **`os.mmap` + `binary` (`io.binary`):** Zero-copy `mmapReadOnly`, `mmapReader`, `mmapLen`, `BinaryReader`, `decodeF32LeToF64`, `f32BitsToF64Bits` — zero manual `malloc`/`free`, allocating only the mmap regions needed for the active mode.
  - **`math` (`*F32`):** Single-precision `powF32`, `sinF32`, `cosF32`, `expF32`, `sqrtF32` via native `f32` C FFI (`powf`/`sinf`/`cosf`/`expf`/`sqrtf`), alongside NEON `.4s` paired `ldp q, q` auto-vectorization for RMSNorm, Attention `W·V` saxpy, residual adds, softmax scale, and `f32` GEMV.
  - **`math.tensor_q8_0` (SoA Q8_0):** Branchless single-pass NEON `q80QuantizeF32Soa` (`fcvtas.4s` + `sqxtn`/`sqxtn2` + `smax.16b`) + 32-byte-aligned SoA 4-row activation-reusing ARM64 NEON `SDOT` kernel (`q80GemvSdotSoaF32ToF32Rows`) with `ldr s` + `zip1` scale packing and direct 16-byte `str q16, [x4]` 4×`f32` output, reusing quantized activations across shared Q/K/V and gate/up projections (`19` quantizations/token, matching `runq.c`).
  - **`thread.pool` (`ThreadPool`):** Multi-core dynamic chunk-stealing dispatch using atomic `nextRow` cursors.
  - **`string` (`str.utf8` + `string`):** Canonical `camelCase` `string.equals` / `string.compare` / `string.bytes` with dual-ABI support for both length-bearing strings and OS `argv` C-strings.
  - **Saga `try / throw / revert` (Ch. 12):** Flat, zero-alloc `erx` error propagation and deterministic OS FD/mmap cleanup — zero nested `case` pyramids.
- **Clean prefill vs decode timing:** Starts the decode timer strictly after prompt prefill (`position >= promptCount - 1`) and reports both `prefill` latency and pure decode `tok/s`, with explicit `maxPromptTokens = 512` bounds enforcement.

---

## Benchmarks (Apple M2, CPU-Only)

Measured in one unified run via [`./scripts/benchmark.sh`](scripts/benchmark.sh) (**5 runs per configuration**, **128 tokens**, `stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`, `lowpowermode=0`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.206` vs Apple Clang 21 (`llama2.c` `run.c` & `runq.c`).

To keep comparisons strictly apples-to-apples, **Unquantized Float (`f32` state)** and **Quantized Q8_0 (`GS=32`, `f32` state)** are reported in separate tables below.

### A. Unquantized Floating-Point (100% Exact Parity with `llama2.c` `run.c`)

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `run.c` unmodified) | `clang -O3`, `f32` (1 accumulator, strict IEEE-754) | 1 | `120.72` | `122.00` | `EXACT` |
| Vir (`vir-llama`, zero-LLVM) | `virc 2026.2.206 -O3`, `f64` (4 accumulators) | 1 | `198.91` | `202.72` | `EXACT` |
| C (`llama2.c` `run.c`, 4-way unroll) | `clang -O3`, `f32` (4 accumulators) | 1 | `278.51` | `278.51` | `EXACT` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, zero-copy `f32` NEON `ldp q` + `fmla`** | **1** | **`685.51`** | **`688.11`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **4** | **`717.53`** | **`740.35`** | **`EXACT`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, zero-copy `f32` NEON + `ThreadPool`** | **8** | **`731.75`** | **`760.15`** | **`EXACT`** |
| C (`llama2.c` `run.c`) | `clang -O3 -ffast-math` (NEON `f32x4` FMA) | 1 | `765.06` | `769.70` | `EXACT` |

**Honest engineering breakdown (Float mode):**
- Both `vir-llama` (`f32`) and `run.c` use 4-byte `f32` weights (zero-copy mmap, `load = 0 ms`) and 4-byte `f32` activation state + KV-cache.
- On 1 thread, zero-LLVM Vir (`685.51 tok/s` median, `688.11` peak) is **5.68× faster than unmodified `run.c` (`clang -O3`)**, **2.46× faster than 4-way unrolled C (`clang -O3`)**, and reaches **89.6% of Apple Clang `-O3 -ffast-math` (`765.06 tok/s`)** — reaching **95.6% median / 98.8% peak** at 8T (`731.75 / 760.15 tok/s`) with **100% `EXACT` output parity**. The remaining ~10% 1T gap vs `-ffast-math` is single-row FP32 GEMV register tiling vs Clang's aggressive loop scheduling.

### B. Quantized Q8_0 (`int8`, `GS = 32` — Apples-to-Apples vs `llama2.c` `runq.c`)

*(Compared directly against Karpathy's [`runq.c`](https://github.com/karpathy/llama2.c/blob/master/runq.c) using the exact same `GS = 32` Q8_0 block quantization and 4-byte `f32` activation state/KV-cache.)*

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity vs `runq.c` |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `runq.c` unmodified) | `clang -O3`, Q8_0 (`GS=32`) | 1 | `1,154.55` | `1,165.14` | `EXACT-Q8` (Ref) |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3 -ffast-math -mcpu=native` | 1 | `1,221.15` | `1,221.15` | `EXACT-Q8` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, SoA Q8_0 4-row `SDOT` + NEON quantizer** | **1** | **`2,105.01`** | **`2,117.59`** | **`q8-alt`** |
| C (`runq.c` + NEON `vdotq_s32` 4-row) | `clang -O3 -mcpu=native` (hand-tuned SIMD) | 1 | `2,351.85` | `2,351.85` | `q8-alt` |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, SoA Q8_0 4-row `SDOT` + `ThreadPool`** | **8** | **`2,442.92`** | **`2,500.70`** | **`q8-alt`** |
| **Vir (`vir-llama`, zero-LLVM)** | **`virc 2026.2.206 -O3`, SoA Q8_0 4-row `SDOT` + `ThreadPool`** | **4** | **`2,484.52`** | **`2,529.89`** | **`q8-alt`** |

**Honest engineering breakdown (Q8_0 mode):**
- **Zero-LLVM Vir breaks 2,100 tok/s on 1 thread and 2,485 tok/s (2,530 peak) on 4 threads:**
  - On 1T, `vir-llama` (`2,105.01 tok/s` median, `2,117.59` peak) beats unmodified `runq.c` `clang -O3` (`1,154.55 tok/s`) by **+82.3% (`1.82×`)**, beats `runq.c` `clang -O3 -ffast-math -mcpu=native` (`1,221.15 tok/s`) by **+72.4% (`1.72×`)**, and reaches **89.5% of hand-tuned C NEON `vdotq_s32` 4-row (`2,351.85 tok/s`)**.
  - On 4T, `vir-llama` reaches **`2,484.52 tok/s` median (`2,529.89` peak)** — **2.15× faster than `runq.c -O3`** and **+5.6% faster than hand-tuned 1T C NEON `vdotq_s32`**, while startup quantization of all 15M weights takes only **`6 ms`** (down from `94 ms` in `v1.3.0`, **15.7× faster**).
- **Why `q8-alt` vs `runq.c` `EXACT-Q8`:** Both `vir-llama` (`fcvtas.4s` ties-away-from-zero with `f32` `invScale = 1.0f / scale` + NEON `sdot`/`fmla`) and hand-tuned C `runq_c_sdot` (`vdotq_s32` + `fmaf`) accumulate in vectorized order rather than scalar `runq.c` + Python banker's rounding (`round()` ties-to-even). In fact, `vir-llama` Q8_0 stays closer to the ground-truth `f32` (`run.c`) storyline (`"Lily wanted to play with the ball, but it was too high up in the sky..."`) than `runq.c`.
- **Remaining ~10.5% 1T gap vs hand-tuned C `vdotq_s32` (`2,105` vs `2,352 tok/s`):** Non-GEMV ops (multi-head attention, softmax, RoPE, SwiGLU) and minor loop overhead in `virc` vs LLVM's out-of-order instruction scheduler.
- **Timing transparency:** `vir-llama` reports pure decode `tok/s` (starting strictly after prompt prefill finishes) plus separate `prefill` latency; `run.c`/`runq.c` start at `pos == 1` (for the 5-token `"Once upon a time"` prompt, both measure >96% decode tokens).

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Download `vir_llama-macos-arm64` from [`v1.4.0`](https://github.com/virgori/vir-llama/releases/tag/v1.4.0):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.4.0/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64

# Fast SoA Q8_0 4-row NEON SDOT (~2,485 tok/s on M2 4T, 6 ms load)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4

# Zero-copy f32 NEON FMA (~732 tok/s on M2 8T, 100% EXACT parity with run.c, 0 ms load)
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f32 4
```

### Option B — Build From Source Using the Bundled `virc 2026.2.206` Compiler (macOS ARM64)

Release [`v1.4.0`](https://github.com/virgori/vir-llama/releases/tag/v1.4.0) includes **`virc-macos-arm64` (`2026.2.206`)** and **`vir-stdlib-2026.2.206.tar.gz`**:

```sh
./scripts/download_stories15m.sh

mkdir -p .virc-sysroot
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.4.0/virc-macos-arm64
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.4.0/vir-stdlib-2026.2.206.tar.gz
chmod +x virc-macos-arm64
tar -xzf vir-stdlib-2026.2.206.tar.gz -C .virc-sysroot

# Compile vir-llama directly to native ARM64 machine code (~273 ms, zero LLVM!)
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
│   ├── model.vri                    # ModelConfig, f32 state & 32B-aligned SoA Q8_0 layout offsets
│   ├── q8_kernel.vri                # Stdlib-First SoA Q8_0 4-row SDOT, NEON quantizer, f32 FMA & chunk-stealing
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
