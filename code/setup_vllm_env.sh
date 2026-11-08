#!/bin/bash
# M0, one time: builds the vLLM venv and downloads Qwen3-8B. Run it as a job: setup_vllm_env.sbatch
# (the Torch login node killed the install 3 times).
set -e
# The cluster's python is 3.9, and vLLM 0.11 crashes on it (uses 3.10 "X | None" syntax).
# uv fetches its own Python 3.12, so no module is needed. uv itself goes to ~/.local/bin.
python -m pip install --user --quiet uv
export PATH=$HOME/.local/bin:$PATH
rm -rf ~/envs/vllm                          # the old 3.9 venv
uv venv --python 3.12 ~/envs/vllm
source ~/envs/vllm/bin/activate
python --version

# Temp files go to scratch: /tmp can be RAM-backed and count against the memory limit.
if [ -d "/scratch/$USER" ]; then export TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache; mkdir -p $TMPDIR; fi
export UV_LINK_MODE=copy                     # cache and venv are on different filesystems
# vLLM pinned: every number in the project comes from this one version.
# --exclude-newer resolves ALL dependencies as they were when vLLM 0.11.0 came out; otherwise
# pip picks transformers 5.x / openai 3.x, which this vLLM was never built against.
uv pip install "vllm==0.11.0" --exclude-newer 2025-10-20
uv pip freeze > env_vllm.txt                 # exact versions, for the report

# Weights go to scratch if it exists (home quota is small), else home. Already downloaded: this only checks.
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-8B'))"
python -c "import vllm, torch; print('OK vllm', vllm.__version__, '| torch', torch.__version__)"
