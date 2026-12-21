#!/bin/bash
# Submit on Talapas:  sbatch experiments/probe_data/train.sbatch
# FILL IN --account (distopialab or intelligent_futures_lab) and the module line below. No < > brackets.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1   # the full 80GB card; plain gpu:1 can hand out a 10GB MIG slice
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=probe-student
#SBATCH --output=probe-student-%j.log

# One-time setup (login node), from the repo dir:
#   python3 -m venv ~/asmg-venv && ~/asmg-venv/bin/pip install torch "transformers>=4.46" peft
# Download the base model on the login node (compute nodes may have no internet), then the job runs offline:
#   HF_HOME=$HOME/hf-cache ~/asmg-venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-1.5B-Instruct')"
# Copy data/probe/student/ (train.jsonl, valid.jsonl) to the same path on Talapas first.
module load YOUR_PYTHON_MODULE   # FILL IN: the same python module you loaded before creating ~/asmg-venv
set -euo pipefail
export HF_HUB_OFFLINE=1
cd ~/asmg   # holds experiments/probe_data/train_peft.py and data/probe/student/{train,valid}.jsonl
export HF_HOME=$HOME/hf-cache   # base model downloaded here on the login node (about 3 GB)
~/asmg-venv/bin/python experiments/probe_data/train_peft.py --data data/probe/student --out out/probe-student
