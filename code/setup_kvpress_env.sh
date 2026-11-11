#!/bin/bash
# M3, one time: builds the kvpress venv (~/envs/kvpress) and downloads the models and SCBench.
# Run it as a job: setup_kvpress_env.sbatch. Kept apart from ~/envs/vllm: kvpress needs transformers >= 4.56,
# and the vLLM venv is pinned to Oct 2025 packages.
set -e
command -v uv >/dev/null || python -m pip install --user --quiet uv     # already there after setup_vllm_env.sh
export PATH=$HOME/.local/bin:$PATH
rm -rf ~/envs/kvpress
uv venv --python 3.12 ~/envs/kvpress
source ~/envs/kvpress/bin/activate
python --version

# Temp files go to scratch: /tmp can be RAM-backed and count against the memory limit.
if [ -d "/scratch/$USER" ]; then export TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache; mkdir -p $TMPDIR; fi
export UV_LINK_MODE=copy
# kvpress pinned. No flash-attn: building it takes hours, and SDPA already uses the flash kernel for BF16 on the
# A100. SnapKV computes its window attention itself, so it does not need eager attention either.
uv pip install "kvpress==0.5.5" datasets
uv pip freeze > env_kvpress.txt              # exact versions, for the report

# Same cache as the vLLM venv, so Qwen3-8B is not downloaded twice.
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
# Qwen2.5-7B-Instruct: a model SCBench reports, for the check against their numbers (not gated).
python -c "from huggingface_hub import snapshot_download as d; [print(d(m)) for m in ('Qwen/Qwen3-8B', 'Qwen/Qwen2.5-7B-Instruct')]"
python -c "from huggingface_hub import snapshot_download as d; print(d('microsoft/SCBench', repo_type='dataset', allow_patterns=['scbench_*/*']))"
python -c "import kvpress, torch, transformers; print('OK kvpress | torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
