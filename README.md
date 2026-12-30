# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — zero LLVM, zero Python, zero PyTorch, zero manual `malloc`/`free`, powered by Vir's canonical `binary` & `os.mmap` standard library.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.193 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.193%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Tested with:** `virc 2026.2.193 (self-hosted)` + Vir v4.0 `io.binary` / `binary` stdlib (`STLB-ISS-0098`) — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle (`v2026.3.0` / `v2027.1.0`, currently finishing pre-release verification).
> - **Not yet publicly released:** Compiling from source requires `virc >= 2026.2.193` with the new `binary` stdlib once published at [virgori/Vir-lang](https://github.com/virgori/Vir-lang).
> - **Try it today without compiling:** Download the prebuilt `vir_llama-macos-arm64` standalone executable (compiled with `virc 2026.2.193 -O3`) directly from [Releases (`v1.1.0`)](https://github.com/virgori/vir-llama/releases/tag/v1.1.0).

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.193` in **~176 ms** (`579 KB` Mach-O binary, zero external ML libraries).

---

## Architecture Highlights

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.4 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **Idiomatic Vir v4.0 Stdlib-First Binary I/O:** Reads checkpoint headers (`stories15M.bin`), BPE vocabularies (`tokenizer.bin`), and bulk IEEE-754 `f32` weights through Vir's canonical `binary` (`io.binary`) library (`BinaryReader`, `decodeF32LeToF64`, `f32BitsToF64Bits`) and `os.mmap` — zero hand-rolled bit-parsing boilerplate and zero manual `malloc`/`free`.
- **Exact FP64 parity mode (`f64`):** Produces **100% character-for-character identical output** (`477/477` chars) to `llama2.c` (`run.c`).
- **Fast Q8_0 ARM64 NEON `SDOT` mode (`q8`):** Quantizes weights on load into `[f64 scale][32 × int8]` blocks (40 bytes/block) and executes 4-row-tiled dot products via Vir's hardware intrinsic `native_sdot_i8x32` (with automatic portable fallback on x86-64).
- **Persistent generation-barrier worker pool:** `llama.cpp`-style spin-then-sleep pool (`src/q8_kernel.vri`) where the main thread executes slice 0 concurrently with background workers — zero per-layer allocations.

---

## Benchmarks (Apple M2, CPU-Only)

Measured in one unified run via [`./scripts/benchmark.sh`](scripts/benchmark.sh) (**5 runs per configuration**, **128 tokens**, `stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.193` vs Apple Clang 21 (`llama2.c` `run.c`).

To keep comparisons strictly apples-to-apples, **Unquantized Float** and **Quantized Q8_0** are reported in separate tables below.

### A. Unquantized Floating-Point (100% Exact Parity with `llama2.c` `run.c`)

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity |
|---|---|---:|---:|---:|---|
| C (`llama2.c` `run.c` unmodified) | `clang -O3`, `f32` (1 accumulator, strict IEEE-754) | 1 | `123.54` | `124.02` | EXACT |
| **Vir (`vir-llama`, zero-LLVM)** | `virc -O3`, `f64` (4 accumulators, 8 B/weight) | 1 | **`168.14`** | `168.39` | **EXACT** |
| C (`llama2.c` `run.c`, 4-way unroll) | `clang -O3`, `f32` (4 accumulators, 4 B/weight) | 1 | `274.89` | `276.09` | EXACT |
| **Vir (`vir-llama`, zero-LLVM)** | `virc -O3`, `f64` (4 accumulators + pool) | 4 | **`278.85`** | `296.29` | **EXACT** |
| C (`llama2.c` `run.c`) | `clang -O3 -ffast-math` (NEON `f32x4` FMA) | 1 | `725.71` | `738.37` | EXACT |

**Honest engineering breakdown (Float mode):**
- `vir-llama` beats unmodified `run.c` under strict `clang -O3` (`168.1` vs `123.5 tok/s`) primarily because `vir-llama` uses 4 independent accumulators (`s0..s3`), whereas unmodified `run.c` uses a single accumulator that strict IEEE-754 `-O3` cannot reassociate.
- Against a **fair 4-way unrolled C `-O3` baseline** (`274.9 tok/s`), single-threaded Vir (`168.1 tok/s`) is `~1.63×` slower — while streaming **2× the memory bandwidth** (`f64` 8 B/weight vs C's `f32` 4 B/weight) and compiling with **zero LLVM**.
- Under `-O3 -ffast-math`, Clang auto-vectorizes `f32x4` NEON FMA (`725.7 tok/s`), which `virc` does not yet emit for scalar dot-product loops (tracked in `VIRC-ISS-0426`).

### B. Quantized Q8_0 (`int8`, `GS = 32` — Apples-to-Apples vs `llama2.c` `runq.c`)

*(Compared directly against Karpathy's [`runq.c`](https://github.com/karpathy/llama2.c/blob/master/runq.c) using the exact same `GS = 32` Q8_0 block quantization — not against FP32 `run.c` above.)*

| Engine | Precision & Kernel | Threads | Median (`tok/s`) | Peak (`tok/s`) | Parity vs `runq.c` |
|---|---|---:|---:|---:|---|
| **Vir (`vir-llama`, zero-LLVM)** | `virc -O3`, Q8_0 NEON `SDOT` (4-row) | 1 | **`857.97`** | `947.37` | **`EXACT-Q8`** |
| **Vir (`vir-llama`, zero-LLVM)** | `virc -O3`, Q8_0 NEON `SDOT` + barrier pool | 4 | **`1,008.38`** | `1,041.85` | **`EXACT-Q8`** |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3`, Q8_0 (`GS=32`) | 1 | `1,076.27` | `1,144.14` | `EXACT-Q8` (Ref) |
| C (`llama2.c` `runq.c` unmodified) | `clang -O3 -ffast-math -mcpu=native` | 1 | `1,209.52` | `1,233.01` | `EXACT-Q8` |
| C (`runq.c` + NEON `vdotq_s32` 4-row) | `clang -O3 -mcpu=native` (hand-tuned SIMD) | 1 | `1,867.65` | `1,984.38` | `q8-alt` |

**Honest engineering breakdown (Q8_0 mode):**
- **100% Exact `runq.c` parity (`EXACT-Q8`):** Both 1T and 4T `vir-llama` Q8_0 modes produce **100% character-for-character identical output** to Karpathy's `runq.c` (`GS=32`).
- **True apples-to-apples speed:** On 1 thread, zero-LLVM Vir (`858.0 tok/s`) reaches **~80% of unmodified `runq.c` (`clang -O3`, `1,076.3 tok/s`)** (`1.25×` gap), and is **`2.18×` slower** than hand-tuned C NEON `vdotq_s32` (`1,867.7 tok/s`).
- **Why C `vdotq_s32` is ~2.18× faster on 1T:** Hand-tuned C loads activation registers (`x0`/`x1`) **once** and reuses them across all 4 rows, whereas Vir's 1-row `native_sdot_i8x32(w, x)` intrinsic reloads `x` 4 times per block; `runq.c` also stores `f32` scales (`36 B/block`) and runs RMSNorm/Attention/RoPE/SwiGLU in `f32` vs Vir's `f64` (`40 B/block`) — both tracked in `VIRC-ISS-0426`.
- **Startup quantization cost:** Decoding `stories15M.bin` (`f32`) via `binary.decodeF32LeToF64` and quantizing 15.2M weights to Q8_0 takes ~`250 ms` once at startup (excluded from `tok/s`, matching `llama2.c`).
- **Heterogeneous core scaling:** On Apple M2 (4 Performance + 4 Efficiency cores), `threads=4` saturates P-cores cleanly (`1,008 tok/s` median); static equal partitioning at `threads=8` waits on E-cores and regresses throughput.

---

## Live Sample Output

**Exact `f64` mode (100% character-identical to `llama2.c` `run.c`):**

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f64 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again
achieved tok/s: 278.850 (127 tokens in 455442 us, mode=f64_exact, threads=4, load=46 ms)
```

**Fast `q8` mode (Q8_0 ARM64 NEON `SDOT`):**

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily's mommy came outside and said, "Lily, it's time to come inside. The sun is going to sleep now." Lily didn't want to go inside yet. She wanted to play with the ball.
But then, Lily's mommy said, "Lily, it's time to come inside now. You
achieved tok/s: 1037.390 (127 tokens in 122422 us, mode=q8_neon_sdot, threads=4, load=249 ms)
```

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Because `virc 2026.2.193` is an **unreleased development compiler** pending the upcoming Vir v4.0 official release, the fastest way to verify on Apple Silicon today is the prebuilt binary from [`v1.1.0`](https://github.com/virgori/vir-llama/releases/tag/v1.1.0):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.1.0/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
```

### Option B — Build From Source (Requires Upcoming Vir v4.0 Compiler `>= 2026.2.193`)

- Requires **`virc >= 2026.2.193`** with canonical `binary` (`io.binary`) stdlib (official release upcoming at [virgori/Vir-lang](https://github.com/virgori/Vir-lang/releases)).

```sh
./scripts/download_stories15m.sh
virc -O3 src/main.vri -o vir_llama

# Fast path: Q8_0 ARM64 NEON SDOT + 4-core worker pool
./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4

# Exact IEEE-754 FP64 parity mode (100% identical to llama2.c run.c)
./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" f64 4
```

### Reproduce the Full Benchmark vs `llama2.c`

```sh
./scripts/benchmark.sh
```

---

## Bonus: Zero-Download Native Vir v4.0 Tensor Demo

Test Vir's **first-class language primitives** (`arena:`, `tensor[f32; ...]`, `**` matmul, `><` hardware FMA, `quantize(..., bits: 8|4)`, and `infer:`) without downloading any checkpoint:

```sh
virc -O3 examples/native_tensor_ai_cpu.vri -o native_tensor_ai_cpu
./native_tensor_ai_cpu
```

Compiles in `~47 ms` into a `96 KB` standalone executable.

---

## Architecture

```text
vir-llama/
├── module.list                      # Explicit Vir module registry
├── src/
│   ├── main.vri                     # CLI runner, os.mmap + binary.BinaryReader / decodeF32LeToF64
│   ├── model.vri                    # ModelConfig, Q8_0 / FP64 layout offsets
│   ├── q8_kernel.vri                # Q8_0 quantizer, 4-row NEON SDOT GEMV, barrier pool
│   ├── transformer.vri              # RMSNorm, RoPE, Multi-Head Attention, KV-Cache, SwiGLU
│   └── tokenizer.vri                # Zero-copy SentencePiece BPE via binary.BinaryReader
├── examples/
│   └── native_tensor_ai_cpu.vri     # Zero-download Vir v4.0 native tensor/FMA/quantize demo
└── scripts/
    ├── download_stories15m.sh       # Fetch stories15M.bin + tokenizer.bin
    └── benchmark.sh                 # Fair apples-to-apples Vir vs llama2.c benchmark harness
```

### Q8_0 Block Format (`40 bytes / 32 weights`)

```text
┌──────────────────────────┬────────────────────────────────────────┐
│  f64 scale (8 bytes)     │  32 × signed int8 weights (32 bytes)   │
└──────────────────────────┴────────────────────────────────────────┘
         └─ dot product computed via `native_sdot_i8x32(w_blk+8, x_blk+8)`
```

---

## Related Projects

- **[virgori/Vir-lang](https://github.com/virgori/Vir-lang)** — The Vir programming language, zero-LLVM self-hosted compiler (`virc`), native LSP (`vir-lsp`), canonical `io.binary` stdlib, and Lean 4 memory soundness proof.
- **[karpathy/llama2.c](https://github.com/karpathy/llama2.c)** — Reference C implementation and `stories15M.bin` checkpoint format.

## License

MIT — see [LICENSE](LICENSE).
