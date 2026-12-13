"""Per-frame position Jacobians of the two hands for the F1 loss (hand-position term).

  python fk_table.py <merged dataset root> <out.npz>
For every frame of the dataset: the 3x7 Jacobian of each hand's TCP position with respect to its own seven arm joints, evaluated at
that frame's ACTION (the commanded joint targets; other joints at the model's neutral values, as in diagnose_grasp.fk).
Saved: J[frame, hand, 3, 7] float32 (hand 0 = right = action dims 0..6, hand 1 = left = action dims 7..13), ep_end[frame] (last global
index of the frame's episode), std14 (the dataset's action standard deviation of the 14 arm dimensions, from meta/stats.json).
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg          # pinocchio first: importing pandas before it loads another libstdc++
import pinocchio as pin
import pandas as pd
root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
names = json.loads((root / "meta/info.json").read_text())["features"]["action"]["names"]
assert names[:14] == dg.ARM14, names
df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "action"]) for f in sorted((root / "data").rglob("*.parquet"))]).sort_values("index")
idx = df["index"].to_numpy(); assert (idx == np.arange(len(idx))).all(), "global index is not 0..N-1"
A = np.stack(df["action"].to_numpy()).astype(np.float64); ep = df["episode_index"].to_numpy()
m = dg.MODEL; model, data = m.model, m.model.createData()
qi = [model.joints[model.getJointId(n)].idx_q for n in dg.ARM14]; vi = [model.joints[model.getJointId(n)].idx_v for n in dg.ARM14]
fid = {"right": m.frame["right"], "left": m.frame["left"]}
J = np.zeros((len(A), 2, 3, 7), np.float32); q = pin.neutral(model); t0 = time.monotonic()
for i in range(len(A)):
    q[qi] = A[i, :14]
    pin.computeJointJacobians(model, data, q); pin.updateFramePlacements(model, data)
    J[i, 0] = pin.getFrameJacobian(model, data, fid["right"], pin.LOCAL_WORLD_ALIGNED)[:3][:, vi[:7]]
    J[i, 1] = pin.getFrameJacobian(model, data, fid["left"], pin.LOCAL_WORLD_ALIGNED)[:3][:, vi[7:]]
ep_end = np.zeros(len(A), np.int64)
for e in np.unique(ep):
    g = np.flatnonzero(ep == e); ep_end[g] = g[-1]
std14 = np.array(json.loads((root / "meta/stats.json").read_text())["action"]["std"][:14], np.float32)
# check on 200 random frames: J * dq against a finite difference of the forward kinematics
rng = np.random.default_rng(0); worst = 0.0
for i in rng.choice(len(A), 200, replace=False):
    dq = rng.normal(0, 1e-4, 14); a2 = A[i, :14] + dq
    for h, (side, sl) in enumerate((("right", slice(0, 7)), ("left", slice(7, 14)))):
        p0 = dg.fk(dg.ARM14, A[i, :14], side); p1 = dg.fk(dg.ARM14, a2, side)
        worst = max(worst, float(np.abs((p1 - p0) - J[i, h] @ dq[sl]).max()))
np.savez_compressed(out, J=J, ep_end=ep_end, std14=std14)
print(f"{root.name}: {len(A)} frames, {len(np.unique(ep))} episodes, {time.monotonic() - t0:.0f} s | |J| mean {np.abs(J).mean():.3f} m/rad | finite-difference check (dq 1e-4 rad): largest mismatch {worst:.2e} m | std14 {std14.round(3).tolist()} -> {out}")
