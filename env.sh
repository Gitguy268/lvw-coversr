# source env.sh: keep every cache on SDrive (the Mac disk is nearly full)
D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_HOME="$D/.cache/hf" UV_CACHE_DIR="$D/.cache/uv" TORCH_HOME="$D/.cache/torch" PYTORCH_ENABLE_MPS_FALLBACK=1
export PATH="$D/.venv/bin:$PATH"
# TMPDIR stays on the Mac: exFAT has no unix sockets, which torch_shm_manager needs
