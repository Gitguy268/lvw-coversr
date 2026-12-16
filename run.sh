#!/usr/bin/env bash
# One stage per step; each can be re-run.  bash run.sh <stage> [args]
#   setup | data | eval-base | train [steps] | eval CKPT | export CKPT | bench | sheet CKPT | publish
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
stage=${1:-help}
shift || true

case "$stage" in
setup)
  [ -d .venv ] || uv venv -q --python 3.13 .venv
  uv pip install -q -r requirements.txt
  [ -f weights/realesr-general-x4v3.pth ] || curl -sSL -o weights/realesr-general-x4v3.pth \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  (cd bench && npm ci && npx playwright install chromium)
  ;;
data)
  python fetch_sources.py meta
  python fetch_sources.py meta large
  python fetch_sources.py images
  python build_dataset.py flatness
  python build_dataset.py build
  [ -f data/synth_train/boxes.json ] || python synth.py train 3000 data/synth_train
  [ -f data/eval_text/boxes.json ] || { python synth.py eval 100 data/eval_text && mkdir -p data/eval_text/hr && mv data/eval_text/synth_*.png data/eval_text/hr/; }
  for s in eval_cc dev_cc eval_text; do [ -d data/$s/lr ] || python evaluate.py prep data/$s; done
  [ -f data/eval_text/readable.json ] || python evaluate.py readable data/eval_text
  [ -f data/patches_hr.npy ] || python train.py --make-patches
  dot_clean -m data raw || true
  ;;
eval-base)
  for m in bicubic base; do for s in eval_cc eval_text; do python evaluate.py score data/$s $m; done; done
  ;;
train)
  /usr/bin/time -l python train.py --steps "${1:-20000}" --out runs/v1 2>&1 | tee -a logs/train_v1.log
  ;;
dev)
  for c in "$@"; do python evaluate.py score data/dev_cc "$c"; done
  ;;
eval)
  for s in eval_cc eval_text; do python evaluate.py score data/$s "$1"; done
  ;;
export)
  python export.py "$1"
  for f in release/*.onnx; do python evaluate.py score data/eval_cc "$f"; done
  ;;
bench)
  node bench/bench.mjs release/lvw-coversr-x4-fp16.onnx release/lvw-coversr-x4-int8.onnx
  ;;
sheet)
  python contact_sheet.py "$1"
  ;;
publish)
  bash scripts/publish.sh
  ;;
*)
  sed -n '2,3p' "$0"
  ;;
esac
