#!/bin/bash
# M4 setup, one time: a SEPARATE vLLM env with FlashInfer, for an FP8 E4M3 KV cache on the A100.
# Why separate: ~/envs/vllm is patched (patch_vllm_fp8_e5m2.sh) and produced M0-M2; installing FlashInfer there
# would also switch vLLM's sampler to FlashInfer, so later BF16/E5M2 runs would no longer match the earlier ones.
# Same resolution as setup_vllm_env.sh (vLLM 0.11.0, torch 2.8.0, --exclude-newer), plus vLLM's own "flashinfer"
# extra, which pins flashinfer-python==0.3.1. Lives on /scratch to keep the home quota free.
# Run in the Jupyter terminal (CPU only, mostly copies from the uv cache):  bash setup_flashinfer_env.sh
set -e
export PATH=$HOME/.local/bin:$PATH                       # uv, installed by setup_vllm_env.sh
V=/scratch/$USER/envs/vllm_fi
mkdir -p /scratch/$USER/envs /scratch/$USER/tmp
[ -d $V ] || uv venv --python 3.12 $V
source $V/bin/activate
export TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache UV_LINK_MODE=copy
uv pip install "vllm[flashinfer]==0.11.0" --exclude-newer 2025-10-20
uv pip freeze > env_vllm_fi.txt                          # exact versions, for the report
python -c "import vllm, torch, flashinfer; print('OK vllm', vllm.__version__, '| torch', torch.__version__, '| flashinfer', flashinfer.__version__)"

# FlashInfer compiles its attention kernels the first time they are used (JIT), which needs nvcc.
# This shows whether this node has it; the GPU job needs it too.
echo "nvcc on PATH: $(command -v nvcc || echo none)"
ls -d /usr/local/cuda* 2>/dev/null || echo "no /usr/local/cuda*"
(module avail cuda 2>&1 || echo "no module command") | head -20
python -c "import torch.utils.cpp_extension as c; print('CUDA_HOME seen by torch:', c.CUDA_HOME)"
