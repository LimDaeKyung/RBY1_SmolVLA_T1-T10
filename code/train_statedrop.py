"""lerobot-train with state dropout (training only): with probability --p, the arm-joint part of the
normalized observation.state (dims 0-13) is replaced by N(0, 1) noise for that sample. Gripper openings
(dims 14-15) are kept. Inference is unchanged. Goal: stop the policy from aiming from the arm state alone.

  python vla_lab/scripts/train_statedrop.py --p 0.5 --max-vram-gb 7.0 -- <lerobot-train arguments>
"""
import argparse, sys, torch
p = argparse.ArgumentParser(); p.add_argument("--p", type=float, default=0.5); p.add_argument("--max-vram-gb", type=float, default=7.0)
a, rest = p.parse_known_args(); rest = rest[1:] if rest and rest[0] == "--" else rest
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 1024 ** 3 / total), 0)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
_fwd = SmolVLAPolicy.forward
def forward(self, batch, *args, **kw):
    if self.training and "observation.state" in batch:
        s = batch["observation.state"].clone()
        drop = torch.rand(s.shape[0], device=s.device) < a.p
        s[drop, ..., :14] = torch.randn_like(s[drop, ..., :14])
        batch = {**batch, "observation.state": s}
    return _fwd(self, batch, *args, **kw)
SmolVLAPolicy.forward = forward
print(f"STATE DROPOUT p={a.p} on dims 0-13", flush=True)
import atexit
atexit.register(lambda: print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB", flush=True))
sys.argv = ["lerobot-train", *rest]
from lerobot.scripts.lerobot_train import main
main()
