"""Rendering check for one task: do the three policy cameras show what they showed before the driver change?

  python render_guard.py <task> <raw folder of a fresh seed-S demonstration>      exit 0 = same, 1 = different

Reference: the baseline demonstration of the same seed in the converted dataset (video frames, recorded 12-02/12-03
with driver 580.178.04). The fresh demonstration comes from the same unchanged oracle, so its states are identical
frame by frame; only the rendering can differ. Compared: frames 0, 1/3, 2/3 of the episode, three cameras, mean
absolute pixel difference (0-255) and difference of the frame-mean brightness. Video compression alone gives about
1-3; a missing robot gave 15-31.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

TASK, RAW = sys.argv[1], Path(sys.argv[2]).expanduser()
THR = 6.0
BASE = Path.home() / "datasets/vla_lab" / TASK
att = json.loads((RAW / "oracle_attempts.jsonl").read_text().splitlines()[0])
if not att.get("saved"):
    print(f"RENDER {TASK}: the fresh demonstration was not saved ({att.get('failure_stage')})"); sys.exit(1)
seed = att["seed"]; ep = RAW / att["raw"]
names = json.loads((ep / "episode.json").read_text())["joint_names"]
ARM = [f"right_arm_{i}" for i in range(7)] + [f"left_arm_{i}" for i in range(7)]
act = np.load(ep / "trajectory.npz")["action"][:, [names.index(n) for n in ARM]].astype(np.float32)
import pandas as pd
df = pd.concat([pd.read_parquet(f) for f in sorted((BASE / "oracle/data").rglob("*.parquet"))]).sort_values("index")
match = None
for e, g in df.groupby("episode_index"):
    A = np.stack(g["action"].to_numpy()).astype(np.float32)[:, :14]
    if len(A) == len(act) and np.abs(A - act).max() < 1e-5:
        match = (int(e), int(g["index"].iloc[0]), len(A)); break
if match is None:
    print(f"RENDER {TASK}: no baseline demonstration with the same actions as the fresh seed {seed} (state differs?)"); sys.exit(1)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo_id=f"local/{TASK}", root=BASE / "oracle")
CAM = {"front": "first_person", "left": "left_hand", "right": "right_hand"}
n = match[2]; worst = 0.0; parts = []
for fr in (0, n // 3, 2 * n // 3):
    it = ds[match[1] + fr]
    for key, folder in CAM.items():
        ref = (it[f"observation.images.{key}"].numpy().transpose(1, 2, 0) * 255.0)
        new = np.asarray(Image.open(ep / folder / f"{fr:06d}.png").convert("RGB")).astype(np.float64)
        d = float(np.abs(ref - new).mean()); b = float(new.mean() - ref.mean())
        worst = max(worst, d); parts.append(f"{key}@{fr} {d:.1f}({b:+.1f})")
ok = worst < THR
print(f"RENDER {TASK} seed {seed} (baseline episode {match[0]}, actions identical): {'SAME' if ok else 'DIFFERENT'}; largest mean abs difference {worst:.1f} (limit {THR}); per camera@frame diff(brightness): " + " ".join(parts))
sys.exit(0 if ok else 1)
