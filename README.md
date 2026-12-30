# vir-llama

**Pure [Vir](https://github.com/virgori/Vir-lang) CPU-only Llama-2 Transformer inference engine — up to `1,002 tok/s` on Apple M2 with Q8_0 ARM64 NEON `SDOT`, zero LLVM, zero Python, zero PyTorch, and zero `malloc`/`free`.**

[![Language: Vir v4.0](https://img.shields.io/badge/language-Vir%20v4.0-blueviolet)](https://github.com/virgori/Vir-lang)
[![Compiler: virc 2026.2.192 (dev / unreleased)](https://img.shields.io/badge/virc-2026.2.192%20(unreleased%20dev)-yellow)](https://github.com/virgori/Vir-lang)
[![Zero LLVM](https://img.shields.io/badge/compiler-Zero--LLVM%20Self--Hosted-brightgreen)](https://github.com/virgori/Vir-lang)
[![CPU Only](https://img.shields.io/badge/runtime-CPU--Only%20NEON%20SDOT-orange)](#benchmarks-apple-m2-cpu-only)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Compiler Version & Release Status Notice:**
> - **Tested with:** `virc 2026.2.192 (self-hosted)` — an **unreleased internal development build** from the upcoming **Vir v4.0** compiler cycle (`v2026.3.0` / `v2027.1.0`, currently finishing pre-release verification).
> - **Not yet publicly released:** The latest public GitHub release of `Vir-lang` is still earlier than `2026.2.192`, so compiling from source requires `virc >= 2026.2.192` once the upcoming Vir v4.0 compiler release is published.
> - **Try it today without compiling:** Download the prebuilt `vir_llama-macos-arm64` standalone executable (compiled with `virc 2026.2.192 -O3`) directly from [Releases (`v1.0.0`)](https://github.com/virgori/vir-llama/releases/tag/v1.0.0).

`vir-llama` runs real pretrained `llama2.c` checkpoints (such as Andrej Karpathy's [`stories15M.bin`](https://huggingface.co/karpathy/tinyllamas)) directly on CPU using a standalone native executable compiled by `virc 2026.2.192` in **~145 ms** (`515 KB` Mach-O binary, no external ML libraries, no C runtime dependencies).

---

## Why `vir-llama`?

- **Zero-LLVM native codegen:** Compiled directly by [`virc`](https://github.com/virgori/Vir-lang) (a 6.4 MB self-hosted Vir compiler) straight to ARM64 / x86-64 machine code — no LLVM, no Clang, no Python, no ONNX Runtime.
- **Hardware ARM64 NEON `SDOT` Q8_0 GEMV:** Quantizes checkpoint weights on load into `[f64 scale][32 × int8]` blocks (40 bytes/block) and executes 4-row-tiled dot products via Vir's hardware intrinsic `native_sdot_i8x32` (with automatic portable fallback on x86-64).
- **`llama.cpp`-style generation-barrier thread pool:** Persistent spin-then-sleep workers (`src/q8_kernel.vri`) where the main thread executes slice 0 concurrently with background workers — zero per-layer allocations and sub-microsecond barrier wakeup.
- **Exact FP64 parity mode (`f64`):** Produces **100% character-for-character identical output** to `llama2.c` (`run.c`) while running **2.07× faster** than `clang -O3` on 4 cores.
- **Zero manual `malloc`/`free`:** Uses Vir's `os.mmap` (`mmapReadOnly` / `mmapAnonymous`) for deterministic memory mapping and cleanup.

---

## Benchmarks (Apple M2, CPU-Only)

Measured across **5 runs** generating **128 tokens** (`stories15M.bin`, greedy decoding `temp=0.0`, prompt `"Once upon a time"`) on **Apple M2 (4 Performance + 4 Efficiency cores, macOS ARM64)** with `virc 2026.2.192` vs Apple Clang 21 (`llama2.c` `run.c`):

| Engine | Mode / Flags | Threads | Median (`tok/s`) | Peak (`tok/s`) | vs `clang -O3` | Output Parity |
|---|---|---:|---:|---:|---:|---|
| **C (`llama2.c`)** | `clang -O3` (strict IEEE-754 `f32`) | 1 | `115.56` | `117.5` | `1.00×` | Reference |
| **C (`llama2.c`)** | `clang -Ofast` (`-ffast-math` NEON `f32`) | 1 | `668.42` | `694.0` | `5.78×` | Exact |
| **Vir (`vir-llama`)** | `virc -O3` (`f64` exact, zero-LLVM) | 1 | `165.42` | `165.8` | **`1.43×`** | **100% Exact** |
| **Vir (`vir-llama`)** | `virc -O3` (`f64` exact + pool) | 4 | `238.74` | `267.5` | **`2.07×`** | **100% Exact** |
| **Vir (`vir-llama`)** | `virc -O3` (**Q8_0 NEON `SDOT`**) | 1 | **`842.28`** | `904.8` | **`7.29×`** | Coherent Q8_0 |
| **Vir (`vir-llama`)** | `virc -O3` (**Q8_0 NEON `SDOT` + pool**) | 4 | **`867.30`** | **`1,002.5`** | **`7.51×`** | Coherent Q8_0 |

> **Hardware scaling note (honest measurement):** On Apple M2 (4 P-cores + 4 E-cores), `threads=4` saturates the 4 Performance cores cleanly. Setting `threads=8` drops throughput to ~`401 tok/s` because the spin-barrier waits on the slower Efficiency cores. Small `768×288` FFN layers execute inline on 1 core (staying L1-hot), while large projections (`d >= 2048`, such as the `32,000×288` vocabulary classifier) fan out across workers.

---

## Live Sample Output

```text
$ ./vir_llama models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily's mommy came outside and said, "Lily, it's time to come inside. The sun is going to sleep now." Lily didn't want to go inside yet. She wanted to play with the ball.
But then, Lily's mommy said, "Lily, it's time to come inside now. You
achieved tok/s: 899.300 (127 tokens in 141220 us, mode=q8_neon_sdot, threads=4, load=278 ms)
```

In exact `f64` mode (`./vir_llama ... f64 4`), the output is **100% character-identical** to Karpathy's `llama2.c` `run.c`:

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again
```

---

## Quickstart (30 Seconds)

### Option A — Run Prebuilt Binary (macOS ARM64, No Compiler Needed)

Because `virc 2026.2.192` is an **unreleased development compiler** pending the upcoming Vir v4.0 official release, the fastest way to verify on Apple Silicon today is the prebuilt binary from [`v1.0.0`](https://github.com/virgori/vir-llama/releases/tag/v1.0.0):

```sh
./scripts/download_stories15m.sh
curl -fLO https://github.com/virgori/vir-llama/releases/download/v1.0.0/vir_llama-macos-arm64
chmod +x vir_llama-macos-arm64
./vir_llama-macos-arm64 models/stories15M.bin models/tokenizer.bin 128 "Once upon a time" q8 4
```

### Option B — Build From Source (Requires Upcoming Vir v4.0 Compiler `>= 2026.2.192`)

- Requires **`virc >= 2026.2.192`** (internal dev build; official release upcoming at [virgori/Vir-lang](https://github.com/virgori/Vir-lang/releases)).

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

Want to test Vir's **first-class language primitives** (`arena:`, `tensor[f32; ...]`, `**` matmul, `><` hardware FMA, `quantize(..., bits: 8|4)`, and `infer:`) without downloading any checkpoint?

```sh
virc -O3 examples/native_tensor_ai_cpu.vri -o native_tensor_ai_cpu
./native_tensor_ai_cpu
```

Compiles in `~61 ms` into a `96 KB` standalone executable.

---

## Architecture

```text
vir-llama/
├── module.list                      # Explicit Vir module registry
├── src/
│   ├── main.vri                     # CLI runner, mmap checkpoint loader, generation loop
│   ├── model.vri                    # ModelConfig, Q8_0 / FP64 offset maps, IEEE-754 f32->f64
│   ├── q8_kernel.vri                # Q8_0 quantizer, 4-row NEON SDOT GEMV, barrier pool
│   ├── transformer.vri              # RMSNorm, RoPE, Multi-Head Attention, KV-Cache, SwiGLU
│   └── tokenizer.vri                # Zero-copy SentencePiece BPE encoder & streaming decoder
├── examples/
│   └── native_tensor_ai_cpu.vri     # Zero-download Vir v4.0 native tensor/FMA/quantize demo
└── scripts/
    ├── download_stories15m.sh       # Fetch stories15M.bin + tokenizer.bin
    └── benchmark.sh                 # Reproducible Vir vs llama2.c benchmark harness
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

- **[virgori/Vir-lang](https://github.com/virgori/Vir-lang)** — The Vir programming language, zero-LLVM self-hosted compiler (`virc`), native LSP (`vir-lsp`), and Lean 4 memory soundness proof.
- **[karpathy/llama2.c](https://github.com/karpathy/llama2.c)** — Reference C implementation and `stories15M.bin` checkpoint format.

## License

MIT — see [LICENSE](LICENSE).
