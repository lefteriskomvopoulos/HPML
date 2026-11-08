#!/bin/bash
#SBATCH --job-name=kv_setup
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_%j.txt

# M0 setup on a compute node: the login node killed the install 3 times (per-user resource cap).
# Course account + A100 partition (the only ones we know it can use); the GPU sits idle here.
#   mkdir -p logs && sbatch setup_vllm_env.sbatch
set -e
cd "$SLURM_SUBMIT_DIR"
hostname
bash setup_vllm_env.sh
