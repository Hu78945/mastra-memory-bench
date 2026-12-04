#!/usr/bin/env sh
# Downloads LongMemEval-S (cleaned) from Hugging Face into data/ (gitignored).
set -e
mkdir -p data
curl -sSL --fail -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
