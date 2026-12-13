"""Rendering before / after the NVIDIA driver change (580.178.04 -> 580.196.07): same seed, same oracle, same frames.
  python driver_change_check.py
Pre-reboot captures: _check/T10_default (T10 seed 0, 2026-12-04 14:23), _check/T10_graspY_s0 (same seed, another run,
identical at frame 0), _check/T4_default and _check/T4_pull20 (T4 seed 0, two runs, identical at frame 0).
Post-reboot capture: _check/T10_default_post_reboot (T10 seed 0, same oracle).
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image

C = Path.home() / "datasets/vla_lab_exp/_check"
CAMS = ["first_person", "left_hand", "right_hand"]


def ep(root):
    r = C / root / "oracle_raw"
    return sorted(r.glob("episode-*"))[0]


def img(e, cam, i):
    return np.asarray(Image.open(e / cam / f"{i:06d}.png").convert("RGB")).astype(np.int16)


def cmp(a, b, frames):
    out = {}
    for cam in CAMS:
        d = [np.abs(img(a, cam, i) - img(b, cam, i)) for i in frames]
        d = np.stack(d)
        out[cam] = (float(d.mean()), float((d > 8).mean() * 100), int(d.max()), float(np.mean([np.abs(img(a, cam, i).mean() - img(b, cam, i).mean()) for i in frames])))
    return out


def line(label, r):
    return f"| {label} | " + " | ".join(f"{r[c][0]:.2f} / {r[c][1]:.2f}% / {r[c][2]} / {r[c][3]:.2f}" for c in CAMS) + " |"


pre, pre2, post = ep("T10_default"), ep("T10_graspY_s0"), ep("T10_default_post_reboot")
za, zb = np.load(pre / "trajectory.npz"), np.load(post / "trajectory.npz")
print("state / action of the T10 seed 0 demonstration, before vs after the driver change:")
for k in ("observation.state", "action", "observation.ee_pose"):
    print(f"   {k}: shape {za[k].shape} vs {zb[k].shape}; bit-identical {bool(za[k].shape == zb[k].shape and np.array_equal(za[k], zb[k]))}; max abs difference {float(np.abs(za[k].astype(np.float64) - zb[k].astype(np.float64)).max()) if za[k].shape == zb[k].shape else float('nan'):.2e}")
n = len(za["action"])
print("\nper camera: mean absolute pixel difference (0-255) / share of pixel values differing by more than 8 / largest difference / difference of the frame-mean brightness")
print("| pair | front (first_person) | left wrist | right wrist |\n|---|---|---|---|")
print(line("BEFORE vs BEFORE: T10 seed 0, two runs on 12-04, frame 0", cmp(pre, pre2, [0])))
t4a, t4b = ep("T4_default"), ep("T4_pull20")
print(line("BEFORE vs BEFORE: T4 seed 0, two runs on 12-03, frame 0", cmp(t4a, t4b, [0])))
print(line("BEFORE vs AFTER: T10 seed 0, frame 0", cmp(pre, post, [0])))
print(line("BEFORE vs AFTER: T10 seed 0, frames 0, 100, 200, 300, 400, 500, 600", cmp(pre, post, [0, 100, 200, 300, 400, 500, 600])))
print(line(f"BEFORE vs AFTER: T10 seed 0, every 10th frame of {n}", cmp(pre, post, list(range(0, n, 10)))))
# a second before-before reference along the whole episode is not available for T10 (the baseline raw frames were removed);
# T4 offers one: the default and pull-0.20 runs are identical until the pull starts (first 100 frames)
print(line("BEFORE vs BEFORE: T4 seed 0, two runs, frames 0, 20, 40, 60, 80", cmp(t4a, t4b, [0, 20, 40, 60, 80])))
