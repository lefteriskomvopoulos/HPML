#!/bin/bash
#SBATCH --job-name=kv_m1_cap
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=00:40:00
#SBATCH --output=logs/m1_cap_%j.txt

# M0 + M1 capacity: BF16 cache, then FP8 cache, each in its own process (frees the GPU in between).
# Prints, per dtype: tokens that fit in the KV pool, max 32K sessions, attention backend chosen.
#   mkdir -p logs results && sbatch m1_capacity.sbatch
# If FP8 fails on the default backend, rerun BOTH dtypes on one that works, e.g.
#   VLLM_ATTENTION_BACKEND=TRITON_ATTN sbatch m1_capacity.sbatch
# (the error message lists valid names), so BF16 vs FP8 is not also a kernel comparison.

# M4 (E4M3 on FlashInfer, separate env from setup_flashinfer_env.sh; "_calib" = scales computed from data):
#   VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER KV_LIST="auto fp8 fp8_calib" \
#     sbatch --time=01:00:00 m1_capacity.sbatch

set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
source ${VENV:-$HOME/envs/vllm}/bin/activate
F=${VENV:-$HOME/envs/vllm}/cuda_env.sh; [ -f $F ] && source $F && echo "CUDA_HOME=$CUDA_HOME (NVIDIA redist nvcc, FlashInfer JIT)"
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
mkdir -p logs results

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
python -c "import flashinfer; print('flashinfer', flashinfer.__version__)" 2>/dev/null || echo "flashinfer: not installed"
echo "VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-default}  VENV=${VENV:-$HOME/envs/vllm}"

# Run 1 (FlashAttention default): BF16 OK; fp8 (=E4M3) fell back to Triton and crashed:
# Triton has no E4M3 type on the A100 (sm80), only E5M2. So the default is now E5M2 on Triton:
#   VLLM_ATTENTION_BACKEND=TRITON_ATTN sbatch m1_capacity.sbatch
for item in ${KV_LIST:-auto fp8_e5m2}; do
  kv=${item%_calib}; extra=""; [ "$item" != "$kv" ] && extra="--calc-kv-scales"   # fp8_calib -> fp8 + computed scales
  log=logs/m1_cap_${item}.log
  echo; echo "===== kv_cache_dtype=$kv $extra ====="
  python -u m1_capacity.py --kv-dtype $kv $extra --out results/m1_cap_${item}.json 2>&1 | tee $log \
    || echo "!! $item FAILED, see $log"
  echo "== summary $item"
  grep -E "GPU KV cache size|Maximum concurrency|[Bb]ackend|Model loading took|CUDA graph|[Ss]cale" $log || true
done
