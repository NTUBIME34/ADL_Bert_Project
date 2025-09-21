#!/usr/bin/env bash
set -euo pipefail

echo "[download.sh] start"
command -v gdown >/dev/null 2>&1 || { echo >&2 "gdown 未安裝"; exit 1; }

# ====== 替換成你的三個 tar.gz 的 Google Drive file id ======
SRC_TGZ_ID="1l4iSIPRZbmAjHQVVCrebKGKJjWdnVt4l"
QA_TGZ_ID="1rCYXag-pWfoEAqOPiieBQgsEiUPhSEX6"
MC_TGZ_ID="1doCME6GTI8kJ1JE6itlFTVVqDFAOE-oe"
# ==========================================================

# 下載暫存＆解壓目標
mkdir -p .cache
mkdir -p workspace/src workspace/qa_reader_roberta workspace/mc_selector_roberta

echo "[download.sh] downloading tarballs..."
gdown --id "${SRC_TGZ_ID}" -O .cache/src.tar.gz
gdown --id "${QA_TGZ_ID}"  -O .cache/qa_reader_roberta.tar.gz
gdown --id "${MC_TGZ_ID}"  -O .cache/mc_selector_roberta.tar.gz

echo "[download.sh] extracting..."
tar -xzf .cache/src.tar.gz                  -C workspace/src
tar -xzf .cache/qa_reader_roberta.tar.gz    -C workspace/qa_reader_roberta
tar -xzf .cache/mc_selector_roberta.tar.gz  -C workspace/mc_selector_roberta

# 若壓縮包內多包了一層同名資料夾，扁平化（可安全跳過）
flatten_if_nested () {
  local dst="$1" ; local name="$2"
  if [ -d "${dst}/${name}" ]; then
    shopt -s dotglob
    mv "${dst}/${name}/"* "${dst}/" || true
    rmdir "${dst:?}/${name}" 2>/dev/null || true
    shopt -u dotglob
  fi
}
flatten_if_nested "workspace/src" "src"
flatten_if_nested "workspace/qa_reader_roberta" "qa_reader_roberta"
flatten_if_nested "workspace/mc_selector_roberta" "mc_selector_roberta"

echo "[download.sh] verifying..."
# src
test -d "workspace/src" || { echo "缺少 workspace/src"; exit 2; }
# 允許你把程式放在包內的 src/ 或根層，下面這兩種其一要存在
if [ ! -f "workspace/src/predict.py" ] && [ ! -f "workspace/src/src/predict.py" ]; then
  echo "找不到 predict.py（預期在 workspace/src/ 內）"; exit 3;
fi
# 確保成為可當套件匯入
[ -f workspace/src/__init__.py ] || : > workspace/src/__init__.py

# models
for d in qa_reader_roberta mc_selector_roberta; do
  test -d "workspace/${d}" || { echo "缺少 workspace/${d}"; exit 4; }
  test -f "workspace/${d}/config.json" || { echo "缺少 workspace/${d}/config.json"; exit 5; }
  if [ ! -f "workspace/${d}/model.safetensors" ] && [ ! -f "workspace/${d}/pytorch_model.bin" ]; then
    echo "缺少 workspace/${d}/(model.safetensors|pytorch_model.bin)"; exit 6;
  fi
  if [ ! -f "workspace/${d}/tokenizer.json" ] && [ ! -f "workspace/${d}/vocab.txt" ]; then
    echo "缺少 workspace/${d}/(tokenizer.json|vocab.txt)"; exit 7;
  fi
done

# 釋放空間
rm -f .cache/*.tar.gz
echo "[download.sh] done"
