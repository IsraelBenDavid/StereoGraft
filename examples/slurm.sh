#!/bin/bash
# Generic batch-job template (adapt the resource lines to your cluster).
#   sbatch examples/slurm.sh configs/wan21_t2s_paper.yaml "A red fox in a snowy forest clearing." outputs/fox
#SBATCH --job-name=stereograft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=stereograft_%j.log
set -euo pipefail
CONFIG=$1
PROMPT=$2
OUT=$3
# source /path/to/.venv-wan/bin/activate      # or .venv-ltx for the LTX-2.3 configs
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
stereograft-t2s --config "$CONFIG" --prompt "$PROMPT" --out "$OUT"
