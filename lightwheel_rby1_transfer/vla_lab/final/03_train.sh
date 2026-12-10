#!/usr/bin/env bash
# Train the final model: smolvla_base + PHASE-SELECTIVE STATE DROPOUT (training only).
#   On frames before the first gripper-close of free-object tasks (T1 T2 T3 T8 T9 T10), the 14 arm-joint
#   state values are replaced by N(0,1) noise with probability 0.5 (normalized space). Other frames keep the state.
#   + colour/sharpness image augmentation (no affine), batch 16, 100,000 steps, cosine decay 100,000, seed 1000.
# RTX 5060 Laptop 8 GB: about 24 h 20 min, peak VRAM 6.37 GB (nvidia-smi 6,522 MiB).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab/merged/RBY1-T1-T10-1000
OUT=${1:-$HOME/vla_lab_runs/smolvla_final_100k}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
./run_python.sh vla_lab/scripts/train_statedrop_phase.py --p 0.5 --no-affine --max-vram-gb 7.0 --dataset-root $D -- \
  --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --policy.scheduler_decay_steps=100000 \
  --dataset.repo_id=local/RBY1-T1-T10-1000 --dataset.root=$D --dataset.image_transforms.enable=true \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
  --batch_size=16 --steps=100000 --save_freq=25000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
  --output_dir=$OUT
