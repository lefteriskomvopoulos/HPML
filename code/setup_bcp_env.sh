#!/bin/bash
# M6 BrowseComp-Plus setup, one time (~30-45 min, mostly downloads and the BM25 index; the GPU stays idle).
# Run it as a job with 64 GB, from the folder that holds m6_bcp_prep.py (the index build needs more memory than the
# Jupyter session has):
#   sbatch --gres=gpu:1 --cpus-per-task=12 --mem=64GB --time=01:30:00 --output=logs/setup_bcp_%j.txt \
#          --wrap "bash setup_bcp_env.sh"          (+ --account=... --partition=...)
#   1. ~/envs/bcp: the agent and the index builder (no torch, no vllm; talks to the server over HTTP)
#   2. queries + corpus from the Hub, BM25 index -> /scratch/$USER/bcp
#   3. the judge's weights (Qwen3-32B-AWQ, ~19 GB) into the HF cache, for m6_bcp_judge.py in ~/envs/vllm
set -e
export PATH=$HOME/.local/bin:$PATH
if [ -d "/scratch/$USER" ]; then
  export HF_HOME=/scratch/$USER/hf_cache TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache; mkdir -p $TMPDIR
  OUT=/scratch/$USER/bcp
else
  export HF_HOME=$HOME/hf_cache; OUT=$HOME/bcp
fi
export UV_LINK_MODE=copy
[ -d ~/envs/bcp ] || uv venv --python 3.12 ~/envs/bcp
uv pip install --python ~/envs/bcp/bin/python pyarrow huggingface_hub scipy numpy PyStemmer jinja2 "transformers==4.57.1"
uv pip freeze --python ~/envs/bcp/bin/python > env_bcp.txt
~/envs/bcp/bin/python m6_bcp_prep.py --out $OUT
~/envs/vllm/bin/python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-32B-AWQ'))"
echo "BrowseComp-Plus ready in $OUT"
