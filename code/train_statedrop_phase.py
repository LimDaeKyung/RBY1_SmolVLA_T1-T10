"""lerobot-train with SELECTIVE state dropout (training only).

Experiment 7 showed: hiding the arm state helps tasks whose grasp target is a randomized free object
(fewer grasp failures, T10 6 -> 17/50) but hurts tasks on fixed fixtures (T6 knob, T7 drawer), whose
positions never change, so the arm state is a valid cue there. This wrapper drops the arm state (dims 0-13,
p per sample) only on frames of the APPROACH to a free object: frames before the first gripper-close command
of an episode, in tasks whose first grasp is a free object (T1 T2 T3 T8 T9 T10). Other frames keep the state.

  python vla_lab/scripts/train_statedrop_phase.py --p 0.5 --dataset-root <merged> -- <lerobot-train arguments>
"""
import argparse, sys, json, csv, os, torch, numpy as np
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--p", type=float, default=0.5); p.add_argument("--max-vram-gb", type=float, default=7.0)
p.add_argument("--dataset-root", required=True)
p.add_argument("--no-affine", action="store_true", help="with --dataset.image_transforms.enable=true: drop the RandomAffine transform (keep colour/sharpness)")
a, rest = p.parse_known_args(); rest = rest[1:] if rest and rest[0] == "--" else rest
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 1024 ** 3 / total), 0)
import pandas as pd
root = Path(a.dataset_root)
FREE = {"T1", "T2", "T3", "T8", "T9", "T10"}
tasks = pd.read_parquet(root / "meta/tasks.parquet")             # index = instruction, column task_index
allowed = {r["Language Instruction"]: r["Task"] for r in csv.DictReader(open(Path(__file__).resolve().parents[2] / "selected_tasks.csv", encoding="utf-8-sig"))}
free_task_idx = {int(tasks.loc[ins, "task_index"]) for ins in tasks.index if allowed.get(ins) in FREE}
data = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index", "task_index", "action"]) for f in sorted(root.glob("data/*/*.parquet"))])
data = data.sort_values("index")
act = np.stack(data["action"].to_numpy())
closed = (act[:, 14] < 0.5) | (act[:, 15] < 0.5)
mask = np.zeros(int(data["index"].max()) + 1, dtype=bool)
for ep, g in data.assign(closed=closed).groupby("episode_index"):
    if int(g["task_index"].iloc[0]) not in free_task_idx:
        continue
    c = g["frame_index"].to_numpy()[g["closed"].to_numpy()]
    first = c.min() if len(c) else g["frame_index"].max() + 1
    mask[g["index"].to_numpy()[g["frame_index"].to_numpy() < first]] = True
MASK = torch.from_numpy(mask)
print(f"SELECTIVE STATE DROPOUT p={a.p}: {mask.sum()} of {len(data)} frames eligible ({mask.mean():.1%}), free-object task indices {sorted(free_task_idx)}", flush=True)
if a.no_affine:
    import lerobot.datasets.transforms as TR
    _init = TR.ImageTransforms.__init__
    def _init_no_affine(self, cfg):
        cfg.tfs = {k: v for k, v in cfg.tfs.items() if k != "affine"}
        cfg.max_num_transforms = min(cfg.max_num_transforms, len(cfg.tfs))
        print(f"IMAGE TRANSFORMS (no affine): {sorted(cfg.tfs)} max {cfg.max_num_transforms}", flush=True)
        _init(self, cfg)
    TR.ImageTransforms.__init__ = _init_no_affine
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
_fwd = SmolVLAPolicy.forward
def forward(self, batch, *args, **kw):
    if self.training and "observation.state" in batch and "index" in batch:
        s = batch["observation.state"].clone()
        elig = MASK[batch["index"].long().cpu()].to(s.device)
        drop = elig & (torch.rand(s.shape[0], device=s.device) < a.p)
        s[drop, ..., :14] = torch.randn_like(s[drop, ..., :14])
        batch = {**batch, "observation.state": s}
        if not getattr(forward, "seen", 0) or forward.seen % 2000 == 0:
            print(f"  batch: eligible {int(elig.sum())}/{len(elig)}, dropped {int(drop.sum())}", flush=True)
        forward.seen = getattr(forward, "seen", 0) + 1
    elif self.training and not getattr(forward, "warned", False):
        forward.warned = True; print("WARNING: no 'index' in batch, state dropout inactive", flush=True)
    return _fwd(self, batch, *args, **kw)
SmolVLAPolicy.forward = forward
import atexit
atexit.register(lambda: print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB", flush=True))
sys.argv = ["lerobot-train", *rest]
from lerobot.scripts.lerobot_train import main
main()
