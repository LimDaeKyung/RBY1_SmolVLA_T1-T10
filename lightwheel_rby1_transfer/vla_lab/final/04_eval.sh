#!/usr/bin/env bash
# Evaluate the final model exactly as the course does (unchanged eval_smolvla.sh, public seeds 100000-100049,
# 50 per task, n_action_steps 50 = the checkpoint default). Inference is not modified by our method.
set -euo pipefail
cd "$(dirname "$0")/../.."
CK=${1:-$HOME/vla_lab_runs/smolvla_final_100k/checkpoints/100000/pretrained_model}
./vla_lab/eval_smolvla.sh --policy-path $CK --output ${2:-$HOME/vla_lab_runs/eval_final} --n-action-steps 50
./run_python.sh vla_lab/scripts/failure_analysis.py --eval ${2:-$HOME/vla_lab_runs/eval_final}
