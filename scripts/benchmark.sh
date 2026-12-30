#!/usr/bin/env bash
set -euo pipefail

VIRC="${VIRC:-virc}"
MODEL="${1:-models/stories15M.bin}"
TOK="${2:-models/tokenizer.bin}"
STEPS="${3:-128}"
PROMPT="${4:-Once upon a time}"

if [ ! -f "$MODEL" ] || [ ! -f "$TOK" ]; then
  echo "Model or tokenizer missing. Run ./scripts/download_stories15m.sh first."
  exit 1
fi

mkdir -p build
echo "Building vir-llama with $VIRC -O3..."
$VIRC -O3 src/main.vri -o build/vir_llama

if [ ! -f build/run.c ]; then
  curl -sSL -o build/run.c "https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c"
fi
if [ ! -f build/runq.c ]; then
  curl -sSL -o build/runq.c "https://raw.githubusercontent.com/karpathy/llama2.c/master/runq.c"
fi

# Generate fair baselines:
#   1. build/run_unroll.c         — 4-way unrolled f32 matmul matching vir-llama's f64 accumulator layout
#   2. build/stories15M_q80_gs32.bin — exact runq.c v2 Q8_0 checkpoint (GS=32) converted from MODEL
#   3. build/runq_sdot.c          — ARM64 NEON vdotq_s32 4-row-tiled C baseline (macOS/Linux ARM64)
python3 - "$MODEL" << 'PY'
import platform, struct, sys

model_path = sys.argv[1]

with open("build/run.c") as f:
    src = f.read()
old = """    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }"""
new = """    for (i = 0; i < d; i++) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = 0;
        for (; j < n - 3; j += 4) {
            s0 += w[i * n + j] * x[j];
            s1 += w[i * n + j + 1] * x[j + 1];
            s2 += w[i * n + j + 2] * x[j + 2];
            s3 += w[i * n + j + 3] * x[j + 3];
        }
        float val = (s0 + s1) + (s2 + s3);
        for (; j < n; j++) val += w[i * n + j] * x[j];
        xout[i] = val;
    }"""
assert old in src
with open("build/run_unroll.c", "w") as f:
    f.write(src.replace(old, new))

# Convert checkpoint into llama2.c runq.c version-2 Q8_0 format (GS=32)
with open(model_path, "rb") as f:
    raw = f.read()
dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack_from("<7i", raw, 0)
shared = 1 if vocab_raw > 0 else 0
vocab_size = abs(vocab_raw)
head_size = dim // n_heads
kv_dim = (dim * n_kv_heads) // n_heads
GS = 32
weights = struct.unpack_from(f"<{(len(raw) - 28) // 4}f", raw, 28)

off = 0
def take(n):
    global off
    s = weights[off:off+n]
    off += n
    return s

tok_emb = take(vocab_size * dim)
rms_att = take(n_layers * dim)
wq = take(n_layers * dim * dim)
wk = take(n_layers * dim * kv_dim)
wv = take(n_layers * dim * kv_dim)
wo = take(n_layers * dim * dim)
rms_ffn = take(n_layers * dim)
w1 = take(n_layers * dim * hidden_dim)
w2 = take(n_layers * hidden_dim * dim)
w3 = take(n_layers * dim * hidden_dim)
rms_final = take(dim)
take(seq_len * head_size)
wcls = tok_emb if shared else take(vocab_size * dim)

def pack_q8(arr, n_tensors, size_each):
    out = bytearray()
    for t in range(n_tensors):
        base = t * size_each
        q_bytes = bytearray(size_each)
        scales = []
        for g in range(size_each // GS):
            gbase = base + g * GS
            wmax = max(abs(arr[gbase + k]) for k in range(GS))
            scale = wmax / 127.0
            scales.append(scale)
            inv = (1.0 / scale) if scale > 0.0 else 0.0
            for k in range(GS):
                v = max(-127, min(127, int(round(arr[gbase + k] * inv))))
                q_bytes[g * GS + k] = v & 0xFF
        out.extend(q_bytes)
        out.extend(struct.pack(f"<{len(scales)}f", *scales))
    return bytes(out)

hdr = struct.pack("<Ii7iBi", 0x616b3432, 2, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared, GS)
hdr += b"\x00" * (256 - len(hdr))
with open("build/stories15M_q80_gs32.bin", "wb") as out:
    out.write(hdr)
    out.write(struct.pack(f"<{len(rms_att)}f", *rms_att))
    out.write(struct.pack(f"<{len(rms_ffn)}f", *rms_ffn))
    out.write(struct.pack(f"<{len(rms_final)}f", *rms_final))
    out.write(pack_q8(tok_emb, 1, vocab_size * dim))
    out.write(pack_q8(wq, n_layers, dim * dim))
    out.write(pack_q8(wk, n_layers, dim * kv_dim))
    out.write(pack_q8(wv, n_layers, dim * kv_dim))
    out.write(pack_q8(wo, n_layers, dim * dim))
    out.write(pack_q8(w1, n_layers, dim * hidden_dim))
    out.write(pack_q8(w2, n_layers, hidden_dim * dim))
    out.write(pack_q8(w3, n_layers, dim * hidden_dim))
    if not shared:
        out.write(pack_q8(wcls, 1, vocab_size * dim))

if platform.machine().lower() in ("arm64", "aarch64"):
    with open("build/runq.c") as f:
        qsrc = f.read()
    old_q = """void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    // inputs to this function are both quantized

    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {

        float val = 0.0f;
        int32_t ival = 0;
        int in = i * n;

        // do the matmul in groups of GS
        int j;
        for (j = 0; j <= n - GS; j += GS) {
            for (int k = 0; k < GS; k++) {
                ival += ((int32_t) x->q[j + k]) * ((int32_t) w->q[in + j + k]);
            }
            val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
            ival = 0;
        }

        xout[i] = val;
    }
}"""
    new_q = """#include <arm_neon.h>
void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    int n_blocks = n / 32;
    int i = 0;
    for (; i < d - 3; i += 4) {
        const int8_t* r0 = w->q + (i + 0) * n;
        const int8_t* r1 = w->q + (i + 1) * n;
        const int8_t* r2 = w->q + (i + 2) * n;
        const int8_t* r3 = w->q + (i + 3) * n;
        const float* s0 = w->s + (i + 0) * n_blocks;
        const float* s1 = w->s + (i + 1) * n_blocks;
        const float* s2 = w->s + (i + 2) * n_blocks;
        const float* s3 = w->s + (i + 3) * n_blocks;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            int boff = b * 32;
            int8x16_t x0 = vld1q_s8(x->q + boff);
            int8x16_t x1 = vld1q_s8(x->q + boff + 16);
            float xs = x->s[b];
            int32x4_t z = vdupq_n_s32(0);
            int32_t d0 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(r0 + boff), x0), vld1q_s8(r0 + boff + 16), x1));
            int32_t d1 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(r1 + boff), x0), vld1q_s8(r1 + boff + 16), x1));
            int32_t d2 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(r2 + boff), x0), vld1q_s8(r2 + boff + 16), x1));
            int32_t d3 = vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(r3 + boff), x0), vld1q_s8(r3 + boff + 16), x1));
            a0 += (float)d0 * (s0[b] * xs);
            a1 += (float)d1 * (s1[b] * xs);
            a2 += (float)d2 * (s2[b] * xs);
            a3 += (float)d3 * (s3[b] * xs);
        }
        xout[i + 0] = a0; xout[i + 1] = a1; xout[i + 2] = a2; xout[i + 3] = a3;
    }
    for (; i < d; i++) {
        const int8_t* r = w->q + i * n;
        const float* sr = w->s + i * n_blocks;
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            int boff = b * 32;
            int32x4_t z = vdupq_n_s32(0);
            int32_t dot = vaddvq_s32(vdotq_s32(vdotq_s32(z, vld1q_s8(r + boff), vld1q_s8(x->q + boff)), vld1q_s8(r + boff + 16), vld1q_s8(x->q + boff + 16)));
            acc += (float)dot * (sr[b] * x->s[b]);
        }
        xout[i] = acc;
    }
}"""
    assert old_q in qsrc
    with open("build/runq_sdot.c", "w") as f:
        f.write(qsrc.replace(old_q, new_q))
PY

echo "Building llama2.c reference binaries with clang..."
clang -O3 -o build/run_c_o3 build/run.c -lm
clang -O3 -o build/run_c_o3_unroll build/run_unroll.c -lm
clang -O3 -ffast-math -o build/run_c_fast build/run.c -lm
clang -O3 -o build/runq_c_o3 build/runq.c -lm
clang -O3 -ffast-math -mcpu=native -o build/runq_c_fast build/runq.c -lm
if [ -f build/runq_sdot.c ]; then
  clang -O3 -mcpu=native -o build/runq_c_sdot build/runq_sdot.c -lm
fi

python3 - "$MODEL" "$TOK" "$STEPS" "$PROMPT" << 'PY'
import os, re, statistics, subprocess, sys

model, tok, steps, prompt = sys.argv[1:5]
q8_model = "build/stories15M_q80_gs32.bin"

def run_bench(cmd, rounds=5):
    scores = []
    text = ""
    for _ in range(rounds):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        combined = res.stdout + "\n" + res.stderr
        m = re.search(r"achieved tok/s:\s*([0-9.]+)", combined)
        scores.append(float(m.group(1)))
        text = "\n".join(l for l in res.stdout.splitlines() if "achieved tok/s:" not in l).strip()
    return statistics.median(scores), max(scores), text

float_configs = [
    ("C (run.c unmodified, clang -O3, f32, 1T)",       ["./build/run_c_o3", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, f64 exact, 1T)",                  ["./build/vir_llama", model, tok, steps, prompt, "f64", "1"]),
    ("C (run.c 4-way unroll, clang -O3, f32, 1T)",     ["./build/run_c_o3_unroll", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, f32 NEON FMA, 1T)",               ["./build/vir_llama", model, tok, steps, prompt, "f32", "1"]),
    ("C (run.c, clang -O3 -ffast-math, f32, 1T)",      ["./build/run_c_fast", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, f32 NEON FMA, 4T)",               ["./build/vir_llama", model, tok, steps, prompt, "f32", "4"]),
    ("Vir (virc -O3, f32 NEON FMA, 8T)",               ["./build/vir_llama", model, tok, steps, prompt, "f32", "8"]),
]

q8_configs = [
    ("C (runq.c unmodified, clang -O3, Q8_0, 1T)",     ["./build/runq_c_o3", q8_model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("C (runq.c, clang -O3 -ffast-math, Q8_0, 1T)",    ["./build/runq_c_fast", q8_model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, Q8_0 4-row SDOT, 1T)",            ["./build/vir_llama", model, tok, steps, prompt, "q8", "1"]),
    ("Vir (virc -O3, Q8_0 4-row SDOT, 4T)",            ["./build/vir_llama", model, tok, steps, prompt, "q8", "4"]),
    ("Vir (virc -O3, Q8_0 4-row SDOT, 8T)",            ["./build/vir_llama", model, tok, steps, prompt, "q8", "8"]),
]
if os.path.exists("build/runq_c_sdot"):
    q8_configs.append(("C (runq.c + NEON vdotq_s32 4-row, -O3, 1T)", ["./build/runq_c_sdot", q8_model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]))

ref_f = None
print("\n=== A. Unquantized Floating-Point (Apples-to-Apples Parity vs run.c) ===")
print(f"{'Engine':47s} | {'Median':>10s} | {'Peak':>10s} | Parity")
print("-" * 86)
for label, cmd in float_configs:
    med, peak, text = run_bench(cmd)
    if ref_f is None:
        ref_f = text
    parity = "EXACT" if text == ref_f else "DIFF"
    print(f"{label:47s} | {med:7.2f} t/s | {peak:7.2f} t/s | {parity}")

ref_q = None
print("\n=== B. Quantized Q8_0 (Apples-to-Apples GS=32 Parity vs runq.c) ===")
print(f"{'Engine':47s} | {'Median':>10s} | {'Peak':>10s} | Parity")
print("-" * 86)
for label, cmd in q8_configs:
    med, peak, text = run_bench(cmd)
    if ref_q is None:
        ref_q = text
    parity = "EXACT-Q8" if text == ref_q else "q8-alt"
    print(f"{label:47s} | {med:7.2f} t/s | {peak:7.2f} t/s | {parity}")
PY
