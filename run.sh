#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "用法: bash ./run.sh /path/to/context.json /path/to/test.json /path/to/pred/prediction.csv"
  exit 1
fi

CTX="$1"
TST="$2"
OUT="$3"

# 用套件方式執行，避免相對路徑 import 問題
# （download.sh 已保證 workspace/src 有 __init__.py）
PYTHONPATH="workspace" python -m src.predict \
  --context "${CTX}" \
  --test "${TST}" \
  --out "${OUT}" \
  --mc_dir "workspace/mc_selector_roberta" \
  --qa_dir "workspace/qa_reader_roberta" \
  --max_length 512 --doc_stride 256 --max_answer_len 64 \
  --mc_topk 2 --mc_temp 1.1 --mc_margin 0.05 --mc_prior 0.2

echo "[run.sh] prediction saved to ${OUT}"
