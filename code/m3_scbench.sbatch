#!/bin/bash
#SBATCH --job-name=kv_m3_scbench
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/m3_scbench_%j.txt

# M3: SnapKV (kvpress) on one SCBench task, one model and one mode, for a list of eviction ratios.
#   sbatch m3_scbench.sbatch MODEL TASK MODE ["RATIOS"]
#   sbatch m3_scbench.sbatch Qwen/Qwen2.5-7B-Instruct scbench_kv query_aware "0 0.5 0.75 0.875"
# Ratio 0 = full cache (no press). 0.5 / 0.75 / 0.875 = 2x / 4x / 8x compression.
# Env: LIMIT (rows per task, default 50), MAXCTX (context tokens, default 32768), MAXNEW (default 128).
# Each ratio writes its own file and is skipped if that file exists, so a timed-out job is resumed by resubmitting.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/kvpress/bin/activate
if [ -d "/scratch/$USER" ]; then export HF_HOME=/scratch/$USER/hf_cache; else export HF_HOME=$HOME/hf_cache; fi
MODEL=${1:-Qwen/Qwen3-8B}; TASK=${2:-scbench_kv}; MODE=${3:-query_aware}; RATIOS=${4:-"0 0.5 0.75 0.875"}
LIMIT=${LIMIT:-50}; MAXCTX=${MAXCTX:-32768}; MAXNEW=${MAXNEW:-128}
TAG=$(basename $MODEL)
mkdir -p logs results/m3
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "model=$MODEL task=$TASK mode=$MODE ratios=[$RATIOS] limit=$LIMIT maxctx=$MAXCTX maxnew=$MAXNEW"

for r in $RATIOS; do
  out=results/m3/${TAG}__${TASK}__${MODE}__r${r}__ctx${MAXCTX}.jsonl
  [ -s $out ] && { echo "== skip $out (exists)"; continue; }
  if [ "$r" = "0" ]; then press=none; else press=snapkv; fi
  echo; echo "===== ratio=$r press=$press -> $out"
  # Write to .part first, so a job killed mid-ratio does not leave a file that looks finished.
  python -u m3_scbench_snapkv.py --model $MODEL --task $TASK --mode $MODE --press $press --ratio $r \
    --limit $LIMIT --max-context $MAXCTX --max-new-tokens $MAXNEW --out $out.part \
    && mv $out.part $out || echo "!! ratio=$r FAILED"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done
python m3_summarize.py results/m3/${TAG}__${TASK}__${MODE}__*.jsonl
