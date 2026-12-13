"""F1 switch: check on fixed batches and calibration of lambda. CPU only (the GPU is training), final model (H2+H3, 25K), no gradient.
  python fk_check.py <fk_table.npz> [n_batches=100]
1) one fixed batch (16 chunks, fixed noise and time): (a) lerobot's own forward, (b) wrapped with weight 0 -> must be bit-identical,
   (c) wrapped with weight 7 -> must equal (a) + 7 * mean(hand-position term), the term recomputed here with numpy from a separate hook.
2) n_batches random batches of 16: mean flow loss, mean hand-position term, lambda = their ratio (the two terms 1:1).
"""
import os, sys, time as _t
from pathlib import Path
DEV = os.environ.get("FK_DEVICE", "cpu")          # "cuda" only when the GPU has room (about 3 GB)
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.set_num_threads(6)
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla import modeling_smolvla as M

RUNS = Path.home() / "vla_lab_runs"; path = RUNS / "smolvla_t4pull20_t7grasp55/checkpoints/last/pretrained_model"
root = Path.home() / "datasets/vla_lab_exp/merged/RBY1-T1-T10-T4pull20-T7grasp55"
table = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 100
policy = SmolVLAPolicy.from_pretrained(str(path)); policy.to(DEV).eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": DEV}})
ds = LeRobotDataset(repo_id="local/x", root=root, delta_timestamps={"action": [i / 15 for i in range(policy.config.chunk_size)]})
z = np.load(table); JT, EP_END, STD = z["J"], z["ep_end"], z["std14"]; N = len(EP_END); K = policy.config.chunk_size
rng = np.random.default_rng(0)


def batch_of(idx):
    items = [ds[int(i)] for i in idx]
    return {k: (torch.stack([it[k] for it in items]) if torch.is_tensor(items[0][k]) else [it[k] for it in items]) for k in items[0]}


def run(batch, noise, time):
    with torch.no_grad():
        loss, d = policy.forward(pre({k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in batch.items()}), noise=noise.clone(), time=time.clone())
    return float(loss), d["losses_after_rm_padding"].detach().cpu().numpy()


idx = sorted(rng.choice(N, 16, replace=False).tolist()); batch = batch_of(idx)
g = torch.Generator().manual_seed(0)
noise = torch.randn(16, K, policy.config.max_action_dim, generator=g).to(DEV); time = (torch.rand(16, generator=g) * 0.998 + 0.001).to(DEV)
cap = {}
hook = policy.model.action_out_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("v", o.detach().cpu().numpy().copy()))
la, per_a = run(batch, noise, time); v = cap["v"]; hook.remove()
# the term, recomputed independently: needs the normalised actions the model saw
with torch.no_grad():
    acts = policy.prepare_action(pre({k: (x.clone() if torch.is_tensor(x) else list(x)) for k, x in batch.items()})).cpu().numpy()
d = v - (noise.cpu().numpy() - acts)
tgt = np.minimum(np.array(idx)[:, None] + np.arange(K)[None], EP_END[idx][:, None])
e = np.einsum("bkhij,bkhj->bkhi", JT[tgt].astype(np.float64), (d[:, :, :14] * STD).reshape(16, K, 2, 7).astype(np.float64))
fk_manual = float((e ** 2).mean())
import train_screen as ts
ts.install_fk_loss(0.0, table); lb, per_b = run(batch, noise, time)
ts.install_fk_loss(7.0, table); lc, per_c = run(batch, noise, time)
print(f"CHECK batch of 16 chunks: (a) original loss {la:.10f} (b) wrapped, weight 0: {lb:.10f}  bit-identical to (a): {bool(np.array_equal(per_a, per_b)) and la == lb} "
      f"(c) wrapped, weight 7: {lc:.10f}  (a) + 7 * manual term: {la + 7 * fk_manual:.10f}  relative difference {abs(lc - (la + 7 * fk_manual)) / lc:.2e} | manual hand-position term {fk_manual:.4e} m^2 "
      f"(rms {100 * fk_manual ** 0.5:.2f} cm per axis) RESULT {'OK' if np.array_equal(per_a, per_b) and abs(lc - (la + 7 * fk_manual)) / lc < 1e-4 else 'MISMATCH'}", flush=True)
# calibration
ts.install_fk_loss(0.0, table); base = []; fk = []; t0 = _t.monotonic()
for b in range(NB):
    idx = rng.choice(N, 16, replace=False).tolist()
    with torch.no_grad():
        loss, _ = policy.forward(pre(batch_of(idx)))
    base.append(float(loss)); fk.append(float(policy.model._fk_last.mean()))
    if (b + 1) % 20 == 0: print(f"  {b + 1} batches, {(_t.monotonic() - t0) / 60:.1f} min", flush=True)
base, fk = np.array(base), np.array(fk)
print(f"CALIBRATION {NB} batches of 16 (final model 25K): flow loss mean {base.mean():.5f} (sd {base.std():.5f}), hand-position term mean {fk.mean():.4e} m^2 (rms {100 * fk.mean() ** 0.5:.2f} cm per axis) "
      f"-> lambda = {base.mean() / fk.mean():.3f}", flush=True)
print(f"LAMBDA {base.mean() / fk.mean():.3f}", flush=True)
