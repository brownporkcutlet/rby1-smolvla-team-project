"""Per-frame grasp-window mask of a merged LeRobot dataset, for the S1 loss weighting.

  python grasp_window.py <dataset root> <out.npz> [before=30] [after=5]
A frame is in the window if it lies from `before` frames before to `after` frames after a frame where a gripper
command switches from open to closed (either hand; action dims 14 and 15, closed < 0.5), within the same episode.
Saved: win[global frame index] (bool), ep_end[global frame index] (last global index of that frame's episode).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
before, after = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (30, 5)
df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index", "action"]) for f in sorted((root / "data").rglob("*.parquet"))]).sort_values("index")
idx = df["index"].to_numpy(); assert (idx == np.arange(len(idx))).all(), "global index is not 0..N-1"
A = np.stack(df["action"].to_numpy()); ep = df["episode_index"].to_numpy()
win = np.zeros(len(idx), bool); ep_end = np.zeros(len(idx), np.int64); n_close = 0
for e in np.unique(ep):
    g = np.flatnonzero(ep == e); lo, hi = g[0], g[-1]; ep_end[g] = hi
    for d in (14, 15):
        c = A[g, d] < 0.5
        for k in np.flatnonzero(c[1:] & ~c[:-1]) + 1:
            win[max(lo, lo + k - before):min(hi, lo + k + after) + 1] = True; n_close += 1
np.savez_compressed(out, win=win, ep_end=ep_end, before=before, after=after)
print(f"{root.name}: {len(idx)} frames, {len(np.unique(ep))} episodes, {n_close} close commands, {int(win.sum())} frames in a window ({100*win.mean():.1f}%) -> {out}")
