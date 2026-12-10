#!/usr/bin/env bash
# Final-model data: 1,000 oracle demonstrations (100 per task, layout seeds 0-2549, all inside 0-9999).
#   T1 T2 T4 T5 T6 T7 T8 T9 : 50 demos of the course oracle (seed 0~) + 50 more (variant plain, seed 1000~)
#   T3 T10                  : 100 SIDE-GRASP demos (variant SG, finger tilt 65 deg; seeds 2000~ and 2500~)
# Each batch is exported to LeRobot v3 and validated (export_dataset.sh --validate). Run from the repo root:
#   ./vla_lab/final/01_collect_data.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab
export ORACLE_SG_TILT=65
for T in T1 T2 T4 T5 T6 T7 T8 T9; do
  ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0
  ./export_dataset.sh --output $D/$T/oracle --format rby1 --validate
  ./vla_lab/collect_variant.sh --variant plain --task $T --num-demos 50 --seed-start 1000 --output $D/$T/plain
  ./export_dataset.sh --output $D/$T/plain --format rby1 --validate
done
for T in T3 T10; do
  for part in a:2000 b:2500; do
    ./vla_lab/collect_variant.sh --variant SG --task $T --num-demos 50 --max-attempts 150 --seed-start ${part#*:} --output $D/$T/SG_${part%%:*}
    ./export_dataset.sh --output $D/$T/SG_${part%%:*} --format rby1 --validate
  done
done
# Raw PNGs (~1 GB per 2 demos) may be deleted after each export passes validation; trajectory.npz is kept.
