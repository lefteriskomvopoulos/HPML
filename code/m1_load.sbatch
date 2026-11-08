#!/bin/bash
#SBATCH --job-name=kv_m1_load
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/m1_load_%j.txt

# M1 serving under load, one cache dtype per job:
#   sbatch m1_load.sbatch auto      # BF16 cache
#   sbatch m1_load.sbatch fp8       # FP8 cache
# Synthetic stand-in for long agent sessions: 30K-token prompts, 256 output tokens, at concurrency
# 2/4/8/16. Above capacity (~4 sessions BF16, ~8 FP8 expected) vLLM must queue or preempt.
# Per level: throughput, TTFT/TPOT/latency p50/p99 (JSON in results/), plus vLLM's own counters
# (preemptions, KV usage, prefix-cache hits) read from /metrics before and after.
# Use the same VLLM_ATTENTION_BACKEND as m1_capacity if you had to set one there.

set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/vllm/bin/activate
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
mkdir -p logs results
KV=${1:-auto}
PORT=8000
echo "kv=$KV  VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-default}"

vllm serve Qwen/Qwen3-8B --dtype bfloat16 --kv-cache-dtype $KV --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --seed 0 --port $PORT > logs/m1_server_${KV}.log 2>&1 &
SERVER=$!
trap "kill $SERVER 2>/dev/null" EXIT

until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 logs/m1_server_${KV}.log; exit 1; }
  sleep 5
done
grep -E "GPU KV cache size|Maximum concurrency|[Bb]ackend" logs/m1_server_${KV}.log || true

metrics() { curl -s localhost:$PORT/metrics | grep -E "^vllm:(num_preempt|kv_cache_usage|gpu_cache_usage|prefix_cache)" > "$1"; }

for C in 2 4 8 16; do
  echo; echo "===== kv=$KV concurrency=$C ====="
  metrics results/m1_metrics_${KV}_c${C}_before.txt
  vllm bench serve --backend vllm --model Qwen/Qwen3-8B --port $PORT \
    --dataset-name random --random-input-len 30000 --random-output-len 256 --ignore-eos \
    --num-prompts $((4 * C)) --max-concurrency $C --seed 0 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,99 \
    --save-result --result-dir results --result-filename m1_load_${KV}_c${C}.json
  metrics results/m1_metrics_${KV}_c${C}_after.txt
  diff results/m1_metrics_${KV}_c${C}_before.txt results/m1_metrics_${KV}_c${C}_after.txt || true
done
