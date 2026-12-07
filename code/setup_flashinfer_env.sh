#!/bin/bash
# M4 setup, one time: a SEPARATE vLLM env with FlashInfer, for an FP8 E4M3 KV cache on the A100.
# Why separate: ~/envs/vllm is patched (patch_vllm_fp8_e5m2.sh) and produced M0-M2; installing FlashInfer there
# would also switch vLLM's sampler to FlashInfer, so later BF16/E5M2 runs would no longer match the earlier ones.
# Same resolution as setup_vllm_env.sh (vLLM 0.11.0, torch 2.8.0, --exclude-newer), plus vLLM's own "flashinfer"
# extra, which pins flashinfer-python==0.3.1. Lives on /scratch to keep the home quota free.
#
# nvcc. FlashInfer compiles its attention kernels the first time they are used (JIT), and the cluster has no CUDA
# compiler (first attempt: "nvcc on PATH: none"). The pip wheel nvidia-cuda-nvcc-cu12 does not help: it holds only
# ptxas (second attempt). So this downloads NVIDIA's redistributable CUDA 12.8.1 archives (nvcc, runtime, CCCL;
# 12.8 = the CUDA torch 2.8.0 is built with) into one CUDA_HOME at $V/cuda. $V/cuda_env.sh points nvcc, torch and
# FlashInfer at it; m1_capacity.sbatch and m6_vllm.sbatch source it when VENV is this env.
#
# Run in the Jupyter terminal (CPU only, a few minutes):  bash setup_flashinfer_env.sh
# It ends with a test build of an FP8 E4M3 kernel for the A100 (sm_80) on this CPU node, compiled and linked the way
# FlashInfer's JIT does it. "nvcc OK" = the GPU job can compile its kernels; an error here costs no GPU time.
set -e
export PATH=$HOME/.local/bin:$PATH                       # uv, installed by setup_vllm_env.sh
V=/scratch/$USER/envs/vllm_fi
mkdir -p /scratch/$USER/envs /scratch/$USER/tmp
[ -d $V ] || uv venv --python 3.12 $V
source $V/bin/activate
export TMPDIR=/scratch/$USER/tmp UV_CACHE_DIR=/scratch/$USER/uv_cache UV_LINK_MODE=copy
uv pip install "vllm[flashinfer]==0.11.0" ninja --exclude-newer 2025-10-20
uv pip freeze > env_vllm_fi.txt                          # exact versions, for the report
python -c "import vllm, torch, flashinfer; print('OK vllm', vllm.__version__, '| torch', torch.__version__, \
'(CUDA', torch.version.cuda + ') | flashinfer', flashinfer.__version__)"

# One CUDA_HOME: NVIDIA's CUDA 12.8.1 archives for nvcc (bin/, nvvm/), the runtime (cuda_runtime.h, cuda_fp8.h,
# libcudart) and CCCL (cub/thrust), file names from the release manifest; then the headers of the other nvidia/*
# pip wheels (curand for vLLM's FlashInfer sampler, ...) without overwriting. Skipped if nvcc is already there.
C=$V/cuda
if [ ! -x $C/bin/nvcc ]; then
  rm -rf $C && mkdir -p $C
  python - > $TMPDIR/cuda_urls.txt <<'EOF'
import json, urllib.request
base = "https://developer.download.nvidia.com/compute/cuda/redist/"
m = json.load(urllib.request.urlopen(base + "redistrib_12.8.1.json"))
for k in ("cuda_nvcc", "cuda_cudart", "cuda_cccl"):
    print(base + m[k]["linux-x86_64"]["relative_path"])
EOF
  while read -r url; do echo "download $url"; curl -fsSL "$url" | tar -xJ --strip-components=1 -C $C; done \
    < $TMPDIR/cuda_urls.txt
fi
NV=$(python -c "import nvidia; print(list(nvidia.__path__)[0])")
for d in $NV/*/include; do cp -rn $d/. $C/include/ || true; done
[ -e $C/lib64 ] || ln -s lib $C/lib64
# nvcc.profile looks for headers and libraries under targets/x86_64-linux, as in a full toolkit install
mkdir -p $C/targets/x86_64-linux
for d in include lib lib64; do ln -sfn ../../$d $C/targets/x86_64-linux/$d; done
cat > $V/cuda_env.sh <<EOF
# written by setup_flashinfer_env.sh: CUDA 12.8.1 (NVIDIA redist), for FlashInfer's JIT (sourced by the sbatch scripts)
export CUDA_HOME=$C CUDA_PATH=$C PATH=$C/bin:\$PATH LD_LIBRARY_PATH=$C/lib64:\${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=8.0 FLASHINFER_CUDA_ARCH_LIST=8.0    # A100 only: compile one architecture
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER                  # JIT cache on /scratch, reused by later jobs
EOF
source $V/cuda_env.sh

echo "gcc: $(gcc --version | head -1)"
nvcc --version | tail -2
python -c "import torch.utils.cpp_extension as c; print('CUDA_HOME seen by torch:', c.CUDA_HOME)"
T=$TMPDIR/fp8_test
cat > $T.cu <<'EOF'
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cub/cub.cuh>
__global__ void dequant(const __nv_fp8_e4m3* x, __nv_bfloat16* y, float scale) {
  y[threadIdx.x] = __float2bfloat16(float(x[threadIdx.x]) * scale);
}
extern "C" void launch(const __nv_fp8_e4m3* x, __nv_bfloat16* y) { dequant<<<1, 32>>>(x, y, 1.0f); }
EOF
nvcc -std=c++17 -arch=sm_80 -Xcompiler -fPIC -c $T.cu -o $T.o
g++ -shared $T.o -L$C/lib64 -lcudart -o $T.so
echo "nvcc OK: FP8 E4M3 kernel compiled and linked for sm_80 ($T.so). The GPU job can JIT-compile FlashInfer."
