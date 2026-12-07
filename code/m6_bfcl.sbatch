#!/bin/bash
#SBATCH --job-name=kv_m6_bfcl
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/m6_bfcl_%j.txt

# M6: BFCL multi-turn accuracy of Qwen3-8B on a compressed KV cache (one press and ratio per job).
#   sbatch m6_bfcl.sbatch PRESS RATIO [CATEGORY]
#   sbatch m6_bfcl.sbatch none 0                  # full cache, same server (the baseline for this sweep)
#   sbatch m6_bfcl.sbatch snapkv 0.5              # 2x; 0.75 = 4x, 0.875 = 8x
#   PRESS: none | snapkv | streaming_llm | turn_aware (M5, needs m5_turn_aware.py next to the server)
#   sbatch m6_bfcl.sbatch snapkv b5120            # budget mode: "b" + tokens per session, system prompt shared
#                                                 # (b20480 / b10240 / b5120 = 2x / 4x / 8x), see the server docstring
# Default category multi_turn_long_context: base never fills even the BF16 pool (M2).
# Env: LIMIT (tasks, evenly spaced over the category, default 50; same ids in every job), PORT, MAXGEN,
#   FP8=1 (server --fp8-cache: keys/values rounded to FP8 E4M3, accuracy only; run folder press becomes <press>_fp8):
#   FP8=1 LIMIT=200 sbatch --time=06:00:00 m6_bfcl.sbatch turn_aware b2560
# BFCL skips tasks that already have a result, so a job that hits the time limit is resumed by resubmitting it.
# Generation stops 10 min before the job time limit, so --time=06:00:00 gives ~5 h 50 min of tasks.
# Thinking is off (the server appends the empty think block); see m6_kvpress_server.py.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
PRESS=${1:-none}; RATIO=${2:-0}; CAT=${3:-multi_turn_long_context}
LIMIT=${LIMIT:-50}; PORT=${PORT:-1053}; MAXGEN=${MAXGEN:-1024}
PTAG=$PRESS; FP8ARG=""
[ "${FP8:-0}" = 1 ] && { PTAG=${PRESS}_fp8; FP8ARG="--fp8-cache"; }
if [[ $RATIO == b* ]]; then MODE="--budget ${RATIO#b}"; TAG=${CAT}__${PTAG}__${RATIO}__n${LIMIT}
else MODE="--ratio $RATIO"; TAG=${CAT}__${PTAG}__r${RATIO}__n${LIMIT}; fi
export LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=$PORT
export BFCL_PROJECT_ROOT=$PWD/results/m6/$TAG
mkdir -p logs $BFCL_PROJECT_ROOT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "press=$PRESS ratio/budget=$RATIO fp8=${FP8:-0} category=$CAT limit=$LIMIT maxgen=$MAXGEN -> $BFCL_PROJECT_ROOT"

# The task subset: LIMIT evenly spaced ids, written where BFCL's --run-ids looks for them
~/envs/bfcl/bin/python - $CAT $LIMIT > $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json <<'EOF'
import json, sys
from bfcl_eval.utils import load_dataset_entry
cat, n = sys.argv[1], int(sys.argv[2])
ids = [e["id"] for e in load_dataset_entry(cat)]
pick = sorted({round(i * (len(ids) - 1) / max(n - 1, 1)) for i in range(min(n, len(ids)))})
print(json.dumps({cat: [ids[i] for i in pick]}))
EOF

( source ~/envs/kvpress/bin/activate
  exec python -u m6_kvpress_server.py --model Qwen/Qwen3-8B --served-name Qwen/Qwen3-8B --press $PRESS \
       $MODE $FP8ARG --max-gen $MAXGEN --port $PORT --log $BFCL_PROJECT_ROOT/server_requests.jsonl ) \
  > logs/m6_server_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
SERVER=$!
trap "kill $SERVER 2>/dev/null" EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 logs/m6_server_${TAG}_${SLURM_JOB_ID}.log; exit 1; }
  sleep 5
done

# One thread: the server holds one session cache (a second concurrent task would reset it on every request).
# Stop 10 min before the job's time limit (any --time) so the score is still written.
TL=$(squeue -h -j $SLURM_JOB_ID -o %l)                     # [D-]HH:MM:SS or MM:SS
D=0; [[ $TL == *-* ]] && { D=${TL%%-*}; TL=${TL#*-}; }
IFS=: read -r -a P <<< "$TL"; [ ${#P[@]} -eq 2 ] && P=(0 "${P[@]}")
GENMIN=110
[[ $D$TL =~ ^[0-9:]+$ ]] && GENMIN=$(( D * 1440 + 10#${P[0]} * 60 + 10#${P[1]} - 10 ))
echo "generate stops after ${GENMIN} min"
SECONDS=0
timeout ${GENMIN}m ~/envs/bfcl/bin/bfcl generate --model Qwen/Qwen3-8B-FC --run-ids \
  --backend vllm --skip-server-setup --num-threads 1 \
  || echo "!! generate stopped (exit $?) after ${SECONDS}s: time limit or error; resubmit to resume"
echo "generate wall time: ${SECONDS}s"

~/envs/bfcl/bin/bfcl evaluate --model Qwen/Qwen3-8B-FC --test-category $CAT --partial-eval || true
~/envs/bfcl/bin/python m6_turns.py $BFCL_PROJECT_ROOT || true    # the login python is 3.9
