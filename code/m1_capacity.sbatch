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

set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/vllm/bin/activate
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
mkdir -p logs results

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
echo "VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-default}"

# Run 1 (FlashAttention default): BF16 OK; fp8 (=E4M3) fell back to Triton and crashed:
# Triton has no E4M3 type on the A100 (sm80), only E5M2. So the default is now E5M2 on Triton:
#   VLLM_ATTENTION_BACKEND=TRITON_ATTN sbatch m1_capacity.sbatch
for kv in ${KV_LIST:-auto fp8_e5m2}; do
  log=logs/m1_cap_${kv}.log
  echo; echo "===== kv_cache_dtype=$kv ====="
  python -u m1_capacity.py --kv-dtype $kv --out results/m1_cap_${kv}.json 2>&1 | tee $log \
    || echo "!! kv=$kv FAILED, see $log"
  echo "== summary kv=$kv"
  grep -E "GPU KV cache size|Maximum concurrency|[Bb]ackend|Model loading took|CUDA graph" $log || true
done
