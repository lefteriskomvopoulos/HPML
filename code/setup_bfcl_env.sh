#!/bin/bash
# M2 setup, one time, CPU only (a few minutes): a separate venv for the BFCL evaluator.
# Separate from ~/envs/vllm because bfcl-eval's own vLLM extra pins vllm==0.8.5; we do NOT install it.
# BFCL only talks to our vllm server over HTTP, so it needs no GPU and no vLLM.
# Run it in the Jupyter terminal (a compute node), not on torch-login:  bash setup_bfcl_env.sh
set -e
export PATH=$HOME/.local/bin:$PATH                      # uv, installed by setup_vllm_env.sh
[ -d ~/envs/bfcl ] || uv venv --python 3.12 ~/envs/bfcl  # bfcl-eval needs Python >= 3.10
source ~/envs/bfcl/bin/activate
if [ -d "/scratch/$USER" ]; then export TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache; mkdir -p $TMPDIR; fi
export UV_LINK_MODE=copy
# transformers: BFCL loads the Qwen3 tokenizer to count tokens.
# soundfile: imported by qwen_agent (which BFCL imports) but not declared as a dependency (run6 crash).
uv pip install bfcl-eval transformers soundfile
uv pip freeze > env_bfcl.txt                            # exact versions, for the report
uv pip show bfcl-eval | head -2
# Same import chain as `bfcl generate`: fails here (CPU) instead of inside a GPU job.
python -c "import bfcl_eval.__main__" && echo "BFCL imports OK"
