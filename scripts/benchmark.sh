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
"$VIRC" -O3 src/main.vri -o build/vir_llama

if [ ! -f build/run.c ]; then
  curl -sSL -o build/run.c "https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c"
fi

# Create a fair 4-way unrolled C baseline matching vir-llama's f64 accumulator layout
python3 - << 'PY'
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
PY

echo "Building llama2.c reference binaries with clang..."
clang -O3 -o build/run_c_o3 build/run.c -lm
clang -O3 -o build/run_c_o3_unroll build/run_unroll.c -lm
clang -O3 -ffast-math -o build/run_c_fast build/run.c -lm

python3 - "$MODEL" "$TOK" "$STEPS" "$PROMPT" << 'PY'
import re, statistics, subprocess, sys

model, tok, steps, prompt = sys.argv[1:5]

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
    ("C (run.c unmodified, clang -O3, f32, 1T)",  ["./build/run_c_o3", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, f64 exact, 1T)",             ["./build/vir_llama", model, tok, steps, prompt, "f64", "1"]),
    ("Vir (virc -O3, f64 exact, 4T)",             ["./build/vir_llama", model, tok, steps, prompt, "f64", "4"]),
    ("C (run.c 4-way unroll, clang -O3, f32, 1T)",["./build/run_c_o3_unroll", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("C (run.c, clang -O3 -ffast-math, f32, 1T)", ["./build/run_c_fast", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
]

q8_configs = [
    ("Vir (virc -O3, Q8_0 NEON SDOT, 1T)",        ["./build/vir_llama", model, tok, steps, prompt, "q8", "1"]),
    ("Vir (virc -O3, Q8_0 NEON SDOT, 4T)",        ["./build/vir_llama", model, tok, steps, prompt, "q8", "4"]),
]

ref = None
print("\n=== A. Unquantized Floating-Point (Apples-to-Apples Parity) ===")
print(f"{'Engine':45s} | {'Median':>10s} | {'Peak':>10s} | Parity")
print("-" * 82)
for label, cmd in float_configs:
    med, peak, text = run_bench(cmd)
    if ref is None:
        ref = text
    parity = "EXACT" if text == ref else "DIFF"
    print(f"{label:45s} | {med:7.2f} t/s | {peak:7.2f} t/s | {parity}")

print("\n=== B. Quantized Q8_0 (int8 + ARM64 NEON SDOT — Separate Precision Class) ===")
print(f"{'Engine':45s} | {'Median':>10s} | {'Peak':>10s} | Output")
print("-" * 82)
for label, cmd in q8_configs:
    med, peak, text = run_bench(cmd)
    print(f"{label:45s} | {med:7.2f} t/s | {peak:7.2f} t/s | coherent-q8")
PY
