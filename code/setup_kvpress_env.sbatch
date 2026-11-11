#!/bin/bash
#SBATCH --job-name=kv_setup_kvpress
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_kvpress_%j.txt

# M3 setup on a compute node (installs on the login node get killed). The GPU is only used for the CUDA check.
#   mkdir -p logs && sbatch setup_kvpress_env.sbatch
set -e
cd "$SLURM_SUBMIT_DIR"
hostname
bash setup_kvpress_env.sh
