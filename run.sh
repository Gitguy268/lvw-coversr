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
  [ -f data/dev_text/boxes.json ] || { python synth.py eval 60 data/dev_text 777 && mkdir -p data/dev_text/hr && mv data/dev_text/synth_*.png data/dev_text/hr/; }
  for s in eval_cc dev_cc eval_text dev_text; do [ -d data/$s/lr ] || python evaluate.py prep data/$s; done
  for s in eval_text dev_text; do [ -f data/$s/readable.json ] || python evaluate.py readable data/$s; done
  [ -f data/patches_hr.npy ] || python train.py --make-patches
  dot_clean -m data raw || true
  ;;
eval-base)
  for m in bicubic base; do for s in eval_cc eval_text; do python evaluate.py score data/$s $m; done; done
  ;;
train)
  # v1: L1 + VGG from the truncated base, stopped at 10k of a 20k schedule (dev LPIPS 0.268, base 0.203)
  [ -f runs/v1/ema_10000.pt ] || python train.py --steps 20000 --stop 10000 --out runs/v1 2>&1 | tee -a logs/train_v1.log
  # v2: distil realesr-general-x4v3's output, with a little L1 + VGG to the HR picture
  [ -f runs/v2/ema_15000.pt ] || python train.py --init runs/v1/ema_10000.pt --steps 15000 --lr 1e-4 \
    --distill 1 --l1 0.2 --percep 0.1 --out runs/v2 2>&1 | tee -a logs/train_v2.log
  # v3: v2 grown to 64x14 (identity layers, same output), more weight on the HR picture for text
  python scripts/grow.py runs/v2/ema_15000.pt 14 runs/v3/init_14.pt
  /usr/bin/time -l python train.py --convs 14 --init runs/v3/init_14.pt --steps "${1:-15000}" --lr 1e-4 \
    --distill 1 --l1 0.5 --percep 0.1 --out runs/v3 2>&1 | tee -a logs/train_v3.log
  ;;
dev)
  for c in "$@"; do for s in dev_cc dev_text; do python evaluate.py score data/$s "$c"; done; done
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
