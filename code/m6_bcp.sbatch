#!/bin/bash
#SBATCH --job-name=kv_m6_bcp
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/m6_bcp_%j.txt

# M6: BrowseComp-Plus with Qwen3-8B (m6_bcp_agent.py), then the Qwen3-32B judge (m6_bcp_judge.py), in one job.
#   sbatch m6_bcp.sbatch vllm                     # full cache on vllm serve + m6_vllm_proxy.py (8 agent threads)
#   sbatch m6_bcp.sbatch snapkv 0.5               # compressed cache on m6_kvpress_server.py (1 thread)
#   sbatch m6_bcp.sbatch none 0                   # full cache on the kvpress server
# Env: LIMIT (queries, evenly spaced over the 830, default 50), THREADS (vllm only, default 8), MAXGEN (1024),
#      MAXCALLS (searches per query, 32). Needs setup_bcp_env.sh (~/envs/bcp, /scratch/$USER/bcp) and ~/envs/vllm.
# The agent stops 25 min before the time limit (judge time); resubmitting resumes the remaining queries.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; DATA=/scratch/$USER/bcp
else export HF_HOME=$HOME/hf_cache; DATA=$HOME/bcp; fi
PRESS=${1:-vllm}; RATIO=${2:-0}
LIMIT=${LIMIT:-50}; MAXGEN=${MAXGEN:-1024}; MAXCALLS=${MAXCALLS:-32}; PORT=1053; VPORT=8000
if [ $PRESS = vllm ]; then TAG=bcp__vllm_auto__n${LIMIT}; THREADS=${THREADS:-8}
else TAG=bcp__${PRESS}__r${RATIO}__n${LIMIT}; THREADS=1; fi
ROOT=$PWD/results/m6/$TAG
mkdir -p logs $ROOT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "press=$PRESS ratio=$RATIO limit=$LIMIT threads=$THREADS maxgen=$MAXGEN maxcalls=$MAXCALLS -> $ROOT"

if [ $PRESS = vllm ]; then
  ( source ~/envs/vllm/bin/activate
    exec vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.90 \
         --seed 0 --port $VPORT ) > logs/m6_bcp_server_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
  SERVER=$!
  ~/envs/bcp/bin/python -u m6_vllm_proxy.py --upstream http://localhost:$VPORT --port $PORT --max-gen $MAXGEN \
    --log $ROOT/server_requests.jsonl > logs/m6_bcp_proxy_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
  PROXY=$!
else
  ( source ~/envs/kvpress/bin/activate
    exec python -u m6_kvpress_server.py --model Qwen/Qwen3-8B --served-name Qwen/Qwen3-8B --press $PRESS \
         --ratio $RATIO --max-gen $MAXGEN --port $PORT --log $ROOT/server_requests.jsonl ) \
    > logs/m6_bcp_server_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
  SERVER=$!; PROXY=$SERVER
fi
trap "kill $SERVER $PROXY 2>/dev/null" EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 logs/m6_bcp_server_${TAG}_${SLURM_JOB_ID}.log; exit 1; }
  sleep 5
done

TL=$(squeue -h -j $SLURM_JOB_ID -o %l)                     # [D-]HH:MM:SS or MM:SS
D=0; [[ $TL == *-* ]] && { D=${TL%%-*}; TL=${TL#*-}; }
IFS=: read -r -a P <<< "$TL"; [ ${#P[@]} -eq 2 ] && P=(0 "${P[@]}")
GENMIN=95
[[ $D$TL =~ ^[0-9:]+$ ]] && GENMIN=$(( D * 1440 + 10#${P[0]} * 60 + 10#${P[1]} - 25 ))
echo "agent stops after ${GENMIN} min"
SECONDS=0
timeout ${GENMIN}m ~/envs/bcp/bin/python -u m6_bcp_agent.py --data $DATA --out $ROOT --limit $LIMIT \
  --threads $THREADS --max-calls $MAXCALLS --max-gen $MAXGEN \
  || echo "!! agent stopped (exit $?) after ${SECONDS}s: time limit or error; resubmit to resume"
echo "agent wall time: ${SECONDS}s"

# Free the GPU for the judge
kill $SERVER $PROXY 2>/dev/null || true; wait $SERVER 2>/dev/null || true
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ] && break; sleep 2; done
~/envs/vllm/bin/python m6_bcp_judge.py --data $DATA $ROOT || true
