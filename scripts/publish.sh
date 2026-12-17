#!/usr/bin/env bash
# Upload the model card + release files to HF, then push the code to GitHub.
set -euo pipefail
cd "$(dirname "$0")/.."
# env.sh moves HF_HOME into the project; the login token stays in the usual place
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
python scripts/check_release.py release
stage=hf/model
mkdir -p "$stage"
cp release/lvw-coversr-x4.safetensors release/lvw-coversr-x4-fp32.onnx release/lvw-coversr-x4-fp16.onnx \
   release/lvw-coversr-x4-int8.onnx hf/LICENSE NOTICE "$stage"/  # weights licence: BSD-3
cp -R results "$stage"/
{ cat hf/card.yml; cat README.md; } > "$stage"/README.md
dot_clean -m hf || true
find "$stage" -name '._*' -delete
hf repo create Lucasgitguy-co/LvW-CoverSR --repo-type model --exist-ok
hf upload Lucasgitguy-co/LvW-CoverSR "$stage" . --commit-message "${1:-Release}"

gh repo view Gitguy268/lvw-coversr >/dev/null 2>&1 ||
  gh repo create Gitguy268/lvw-coversr --public --description "4x super-resolution for album covers and flat graphic art, fast enough for WebGPU" --source . --remote origin
git -c credential.helper= -c credential.helper='!gh auth git-credential' push -u origin HEAD:main
git fetch origin && git status -sb | head -1
