#!/bin/bash
# Submit on Talapas:  sbatch experiments/probe_data/train.sbatch
# FILL IN the two placeholders below from your Talapas account (I don't know your account or partition names):
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=probe-student
#SBATCH --output=probe-student-%j.log

# One-time setup (login node), from the repo dir:
#   python3 -m venv ~/asmg-train && ~/asmg-train/bin/pip install torch "transformers>=4.46" peft
# Copy data/probe/student/ (train.jsonl, valid.jsonl) to the same path on Talapas first.
set -euo pipefail
export HF_HOME=${HF_HOME:-/projects/$USER/hf-cache}   # model download goes to project space, not /home
~/asmg-train/bin/python experiments/probe_data/train_peft.py --data data/probe/student --out out/probe-student
