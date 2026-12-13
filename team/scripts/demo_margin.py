"""Success margin of the oracle demonstrations for the articulated tasks (read-only).

  python demo_margin.py T4 T5 ...        (reads <task>/oracle_raw or, after cleanup, <task>/oracle_raw_meta)

Per episode it reads success_state.jsonl (per-step fixture joint values and the success predicate) and
trajectory.npz (teleop.command[:, 7] = gripper-open flag of the hand in use, [:, 6] = right hand flag).
"""
import json, sys, statistics as st
from pathlib import Path
import numpy as np

DATA = Path.home() / "datasets/vla_lab"
SPEC = {  # task: (joint name, threshold, closing?)
    "T4": ("StorageFurniture136_Drawer001_joint", 0.5 * 0.2296, False),
    "T7": ("StorageFurniture136_Drawer001_joint", 0.3 * 0.2296, False),
    "T9": ("StorageFurniture136_Drawer003_joint", 0.005 * 0.2296, True),
    "T5": ("microjoint", 0.6 * np.pi / 2, False),
    "T6": ("knob_center_joint", 0.35, False),
}


def series(ep, joint):
    out, pred = [], []
    for line in (ep / "success_state.jsonl").open():
        d = json.loads(line)
        v = None
        for art in d["articulations"].values():
            names = art["data"].get("joint_names", [])
            if joint in names:
                v = art["data"]["joint_pos"][0][names.index(joint)]
        out.append(v); pred.append(bool(d["predicate"]))
    return np.array(out, dtype=float), np.array(pred)


def q(xs):
    xs = sorted(xs)
    return f"min {xs[0]:.4f} / median {st.median(xs):.4f} / max {xs[-1]:.4f}"


for task in sys.argv[1:]:
    joint, need, closing = SPEC[task]
    root = DATA / task / "oracle_raw"
    if not root.is_dir():
        root = DATA / task / "oracle_raw_meta"
    finals, extremes, first_ok, margins, grip_after, starts = [], [], [], [], [], []
    eps = sorted(p.parent for p in root.glob("episode-*/success_state.jsonl"))
    for ep in eps:
        s, pred = series(ep, joint)
        ok = (s <= need) if closing else (s >= need)
        finals.append(s[-1]); starts.append(s[0])
        extremes.append(s.min() if closing else s.max())
        margins.append((need - s[-1]) if closing else (s[-1] - need))
        i = int(np.argmax(ok)) if ok.any() else -1
        first_ok.append(i)
        tr = np.load(ep / "trajectory.npz")["teleop.command"]
        opened = tr[:, 7] > 0.5
        # first step at/after the crossing where the active hand's gripper is open again (= hand let go)
        rel = [k for k in range(max(i, 0), len(opened)) if opened[k] and not opened[k - 1]] if i >= 0 else []
        grip_after.append((rel[0] - i) if rel else None)
    n = len(eps)
    unit = "rad" if task in ("T5", "T6") else "m"
    print(f"== {task}  {joint}  need {'<=' if closing else '>='} {need:.4f} {unit}  ({n} demos, source {root.name})")
    print(f"   start value          : {q(starts)}")
    print(f"   final value          : {q(finals)}")
    print(f"   {'min' if closing else 'max'} value            : {q(extremes)}")
    print(f"   final margin over need: {q(margins)} {unit}  (relative to need: {st.median(margins) / (abs(need) if need else 1) * 100:.0f}% median)")
    fo = [f for f in first_ok if f >= 0]
    print(f"   step of first crossing: {q([float(x) for x in fo])} of {len(np.load(eps[0] / 'trajectory.npz')['action'])} steps (15 fps)")
    ga = [g for g in grip_after if g is not None]
    if ga:
        print(f"   steps from crossing to gripper re-open: {q([float(x) for x in ga])}  ({st.median(ga) / 15:.2f} s median)")
