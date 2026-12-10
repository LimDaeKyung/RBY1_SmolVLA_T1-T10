#!/usr/bin/env bash
# Merge the 20 per-task datasets into one LeRobot dataset (1,000 episodes, 374,998 frames).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab
./run_python.sh vla_lab/scripts/merge_datasets.py \
  --inputs $D/T{1,2,4,5,6,7,8,9}/oracle $D/T{1,2,4,5,6,7,8,9}/plain $D/T3/SG_a $D/T3/SG_b $D/T10/SG_a $D/T10/SG_b \
  --output $D/merged/RBY1-T1-T10-1000 --repo-id local/RBY1-T1-T10-1000
