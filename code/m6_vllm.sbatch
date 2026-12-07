#!/bin/bash
#SBATCH --job-name=kv_m6_vllm
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/m6_vllm_%j.txt

# M6 anchor: the same BFCL tasks on vllm serve (full cache, thinking off via m6_vllm_proxy.py), to check that
# m6_kvpress_server.py with --press none gives the same accuracy as a standard server.
#   sbatch m6_vllm.sbatch [KV_DTYPE] [CATEGORY]
#   LIMIT=200 sbatch m6_vllm.sbatch                 # BF16 cache, multi_turn_long_context, same 200 ids as m6_bfcl
#   VLLM_ARGS="..." LIMIT=200 sbatch m6_vllm.sbatch fp8   # e.g. an FP8 cache (M4), extra vllm serve flags in VLLM_ARGS
#   VLLM_ATTENTION_BACKEND=TRITON_ATTN LIMIT=50 sbatch m6_vllm.sbatch fp8_e5m2     # M1's E5M2 cache (patched env)
#   VENV=/scratch/$USER/envs/vllm_fi VLLM_ATTENTION_BACKEND=FLASHINFER LIMIT=50 sbatch m6_vllm.sbatch fp8
#   ... SUFFIX=_calib VLLM_ARGS="--calculate-kv-scales" ... sbatch m6_vllm.sbatch fp8   # M4: E4M3, scales from data
# Env: LIMIT (default 50), THREADS (default 8; vLLM batches them), MAXGEN (1024, as on the kvpress server),
# VENV (vLLM env, default ~/envs/vllm; sources its cuda_env.sh if there, see setup_flashinfer_env.sh),
# SUFFIX (added to the run name, e.g. _calib, so runs with other VLLM_ARGS get their own folder).
# Needs ~/envs/vllm (setup_vllm_env.sbatch) and ~/envs/bfcl.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
KV=${1:-auto}; CAT=${2:-multi_turn_long_context}
LIMIT=${LIMIT:-50}; THREADS=${THREADS:-8}; MAXGEN=${MAXGEN:-1024}; PORT=1053; VPORT=8000
TAG=${CAT}__vllm_${KV}${SUFFIX:-}__n${LIMIT}
VENV=${VENV:-$HOME/envs/vllm}
export LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=$PORT
export BFCL_PROJECT_ROOT=$PWD/results/m6/$TAG
mkdir -p logs $BFCL_PROJECT_ROOT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "vllm kv=$KV category=$CAT limit=$LIMIT threads=$THREADS maxgen=$MAXGEN args=${VLLM_ARGS:-} -> $BFCL_PROJECT_ROOT"

# Same task subset as m6_bfcl.sbatch
~/envs/bfcl/bin/python - $CAT $LIMIT > $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json <<'EOF'
import json, sys
from bfcl_eval.utils import load_dataset_entry
cat, n = sys.argv[1], int(sys.argv[2])
ids = [e["id"] for e in load_dataset_entry(cat)]
pick = sorted({round(i * (len(ids) - 1) / max(n - 1, 1)) for i in range(min(n, len(ids)))})
print(json.dumps({cat: [ids[i] for i in pick]}))
EOF

( source $VENV/bin/activate
  [ -f $VENV/cuda_env.sh ] && source $VENV/cuda_env.sh
  echo "VENV=$VENV VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-default} CUDA_HOME=${CUDA_HOME:-none}"
  exec vllm serve Qwen/Qwen3-8B --dtype bfloat16 --kv-cache-dtype $KV --max-model-len 40960 \
       --gpu-memory-utilization 0.90 --seed 0 --port $VPORT ${VLLM_ARGS:-} ) > logs/m6_vllm_server_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
SERVER=$!
~/envs/bfcl/bin/python -u m6_vllm_proxy.py --upstream http://localhost:$VPORT --port $PORT --max-gen $MAXGEN \
  --log $BFCL_PROJECT_ROOT/server_requests.jsonl > logs/m6_vllm_proxy_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
PROXY=$!
trap "kill $SERVER $PROXY 2>/dev/null" EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "vllm died"; tail -40 logs/m6_vllm_server_${TAG}_${SLURM_JOB_ID}.log; exit 1; }
  kill -0 $PROXY 2>/dev/null || { echo "proxy died"; tail -40 logs/m6_vllm_proxy_${TAG}_${SLURM_JOB_ID}.log; exit 1; }
  sleep 5
done
grep -E "GPU KV cache size|Maximum concurrency" logs/m6_vllm_server_${TAG}_${SLURM_JOB_ID}.log || true

# Stop 10 min before the job's time limit (any --time) so the score is still written.
TL=$(squeue -h -j $SLURM_JOB_ID -o %l)                     # [D-]HH:MM:SS or MM:SS
D=0; [[ $TL == *-* ]] && { D=${TL%%-*}; TL=${TL#*-}; }
IFS=: read -r -a P <<< "$TL"; [ ${#P[@]} -eq 2 ] && P=(0 "${P[@]}")
GENMIN=110
[[ $D$TL =~ ^[0-9:]+$ ]] && GENMIN=$(( D * 1440 + 10#${P[0]} * 60 + 10#${P[1]} - 10 ))
echo "generate stops after ${GENMIN} min"
SECONDS=0
timeout ${GENMIN}m ~/envs/bfcl/bin/bfcl generate --model Qwen/Qwen3-8B-FC --run-ids \
  --backend vllm --skip-server-setup --num-threads $THREADS \
  || echo "!! generate stopped (exit $?) after ${SECONDS}s: time limit or error; resubmit to resume"
echo "generate wall time: ${SECONDS}s"

~/envs/bfcl/bin/bfcl evaluate --model Qwen/Qwen3-8B-FC --test-category $CAT --partial-eval || true
~/envs/bfcl/bin/python m6_turns.py $BFCL_PROJECT_ROOT || true
