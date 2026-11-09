#!/bin/bash
#SBATCH --job-name=kv_m2_bfcl
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/m2_bfcl_%j.txt

# M2: BFCL multi-turn accuracy of Qwen3-8B with a BF16 or FP8-E5M2 KV cache (one cache type per job).
#   sbatch m2_bfcl.sbatch auto          # BF16 cache
#   sbatch m2_bfcl.sbatch fp8_e5m2      # FP8 cache (needs patch_vllm_fp8_e5m2.sh + VLLM_ATTENTION_BACKEND=TRITON_ATTN)
#   optional 2nd arg: test category (default multi_turn_base, 200 tasks)
# We start our own vllm serve (so we control --kv-cache-dtype) and BFCL talks to it (--skip-server-setup).
# BFCL settings are its official Qwen3-8B ones: it builds the prompt itself (Qwen/Qwen3-8B-FC = native
# <tool_call> format), thinking stays ON, temperature 0.001, up to 4096 new tokens per call.
# --max-model-len 40960: BFCL assumes Qwen3's full 40,960-token window when it sizes max_tokens.
# Generation stops at 50 min so the score and the vLLM counters are still saved inside the 1-hour job.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
KV=${1:-auto}; CAT=${2:-multi_turn_base}; PORT=1053; THREADS=${THREADS:-16}
export LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=$PORT
export BFCL_PROJECT_ROOT=$PWD/results/bfcl_$KV            # own result/ and score/ per cache type
mkdir -p logs results $BFCL_PROJECT_ROOT
echo "kv=$KV  category=$CAT  threads=$THREADS  VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-default}"

( source ~/envs/vllm/bin/activate
  exec vllm serve Qwen/Qwen3-8B --dtype bfloat16 --kv-cache-dtype $KV --max-model-len 40960 \
       --gpu-memory-utilization 0.90 --seed 0 --port $PORT ) > logs/m2_server_${KV}.log 2>&1 &
SERVER=$!
trap "kill $SERVER 2>/dev/null" EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 logs/m2_server_${KV}.log; exit 1; }
  sleep 5
done
grep -E "GPU KV cache size|Maximum concurrency|[Bb]ackend" logs/m2_server_${KV}.log || true

SECONDS=0
timeout 50m ~/envs/bfcl/bin/bfcl generate --model Qwen/Qwen3-8B-FC --test-category $CAT \
  --backend vllm --skip-server-setup --num-threads $THREADS \
  || echo "!! generate stopped (exit $?) after ${SECONDS}s: time limit or error, see above"
echo "generate wall time: ${SECONDS}s"

# vLLM's own counters: prompt/generation length histograms (= how long the agent histories get),
# prefix-cache hits, preemptions, KV usage
curl -s localhost:$PORT/metrics | grep -E "^vllm:(num_preempt|prefix_cache|request_prompt_tokens|request_generation_tokens|kv_cache_usage)" \
  > results/m2_metrics_${KV}_${CAT}.txt || true

# --partial-eval scores whatever finished, so a cut-off run still gives a number (with its task count)
~/envs/bfcl/bin/bfcl evaluate --model Qwen/Qwen3-8B-FC --test-category $CAT --partial-eval || true
cat $BFCL_PROJECT_ROOT/score/data_multi_turn.csv 2>/dev/null || ls -R $BFCL_PROJECT_ROOT/score
