"""Check of the S1 switch on one fixed batch (16 chunks, fixed noise and time), final model, no gradient:
 (a) lerobot's own forward, (b) wrapped with weight 1, (c) wrapped with weight 5.
 (a) and (b) must be bit-identical; (c) must equal the mean of (a)'s per-step losses times the weights.
  python check_grasp_weight.py <grasp_window.npz>
"""
import os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import numpy as np

RUNS = Path.home() / "vla_lab_runs"; path = RUNS / "smolvla_t4pull20_t7grasp55/checkpoints/last/pretrained_model"
root = Path.home() / "datasets/vla_lab_exp/merged/RBY1-T1-T10-T4pull20-T7grasp55"
policy = SmolVLAPolicy.from_pretrained(str(path)); policy.to("cuda").eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": "cuda"}})
ds = LeRobotDataset(repo_id="local/x", root=root, delta_timestamps={"action": [i / 15 for i in range(policy.config.chunk_size)]})
z = np.load(sys.argv[1]); win = z["win"]
rng = np.random.default_rng(0)
idx = sorted(set(rng.choice(np.flatnonzero(win), 8, replace=False).tolist() + rng.choice(len(win), 8, replace=False).tolist()))
items = [ds[int(i)] for i in idx]
batch = {k: (torch.stack([it[k] for it in items]) if torch.is_tensor(items[0][k]) else [it[k] for it in items]) for k in items[0]}
g = torch.Generator().manual_seed(0)
noise = torch.randn(len(idx), policy.config.chunk_size, policy.config.max_action_dim, generator=g).cuda(); time = (torch.rand(len(idx), generator=g) * 0.998 + 0.001).cuda()


def run():
    with torch.no_grad():
        loss, d = policy.forward(pre({k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in batch.items()}), noise=noise.clone(), time=time.clone())
    return loss.detach().cpu(), d["losses_after_rm_padding"].detach().cpu()


la, per_a = run()
import train_screen as ts                                  # importing installs nothing (GRASP_LOSS_WEIGHT unset)
ts.install_grasp_weight(1.0, sys.argv[1]); lb, per_b = run()
ts.install_grasp_weight(5.0, sys.argv[1]); lc, per_c = run()
EP_END = torch.from_numpy(z["ep_end"]); WIN = torch.from_numpy(win); ii = torch.tensor(idx)
tgt = torch.minimum(ii[:, None] + torch.arange(policy.config.chunk_size)[None], EP_END[ii][:, None]); w = 1 + 4 * WIN[tgt].float()
manual = (per_a * w[:, :, None]).mean()
print(f"batch of {len(idx)} chunks; weighted target steps {int((w > 1).sum())} of {w.numel()}")
print(f"(a) original loss {la.item():.10f}")
print(f"(b) wrapped, weight 1: {lb.item():.10f}  bit-identical to (a): {bool(torch.equal(la, lb) and torch.equal(per_a, per_b))}")
print(f"(c) wrapped, weight 5: {lc.item():.10f}  manual weighting of (a): {manual.item():.10f}  relative difference {abs(lc.item() - manual.item()) / manual.item():.2e}")
print("RESULT", "OK" if torch.equal(la, lb) and torch.equal(per_a, per_b) and abs(lc.item() - manual.item()) / manual.item() < 1e-5 else "MISMATCH")
