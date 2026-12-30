#!/usr/bin/env bash
set -euo pipefail

mkdir -p models
echo "Downloading Karpathy's TinyLlama stories15M.bin (~58 MB) and tokenizer.bin..."
curl -fL --progress-bar -o models/stories15M.bin \
  "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin"
curl -fL --progress-bar -o models/tokenizer.bin \
  "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"

ls -lh models/stories15M.bin models/tokenizer.bin
echo "Done. Run: ./vir_llama models/stories15M.bin models/tokenizer.bin 128 \"Once upon a time\" q8 4"
