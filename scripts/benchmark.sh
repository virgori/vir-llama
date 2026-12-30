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

echo "Building llama2.c reference binaries with clang..."
clang -O3 -o build/run_c_o3 build/run.c -lm
clang -O3 -ffast-math -o build/run_c_fast build/run.c -lm

python3 - "$MODEL" "$TOK" "$STEPS" "$PROMPT" << 'PY'
import re, statistics, subprocess, sys

model, tok, steps, prompt = sys.argv[1:5]

def run_bench(cmd, rounds=5):
    scores = []
    text = ""
    for _ in range(rounds):
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        m = re.search(r"achieved tok/s:\s*([0-9.]+)", out)
        scores.append(float(m.group(1)))
        text = "\n".join(l for l in out.splitlines() if "achieved tok/s:" not in l).strip()
    return statistics.median(scores), max(scores), [round(x, 1) for x in scores], text

configs = [
    ("C (clang -O3, f32, 1T)",              ["./build/run_c_o3", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("C (clang -O3 -ffast-math, f32, 1T)",  ["./build/run_c_fast", model, "-z", tok, "-t", "0.0", "-n", steps, "-i", prompt]),
    ("Vir (virc -O3, f64 exact, 1T)",       ["./build/vir_llama", model, tok, steps, prompt, "f64", "1"]),
    ("Vir (virc -O3, f64 exact, 4T)",       ["./build/vir_llama", model, tok, steps, prompt, "f64", "4"]),
    ("Vir (virc -O3, Q8_0 NEON SDOT, 1T)",  ["./build/vir_llama", model, tok, steps, prompt, "q8", "1"]),
    ("Vir (virc -O3, Q8_0 NEON SDOT, 4T)",  ["./build/vir_llama", model, tok, steps, prompt, "q8", "4"]),
]

ref = None
print(f"\n{'Engine':40s} | {'Median':>10s} | {'Peak':>10s} | Parity")
print("-" * 78)
for label, cmd in configs:
    med, peak, runs, text = run_bench(cmd)
    if ref is None:
        ref = text
    parity = "EXACT" if text == ref else "quantized-q8"
    print(f"{label:40s} | {med:7.2f} t/s | {peak:7.2f} t/s | {parity}")
PY
