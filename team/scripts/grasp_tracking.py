"""How far the hand at the grasp follows the object's INITIAL position (demonstrations: slope 1).
Policy episodes where the object was pushed more than 1 cm before the close are left out. Reported three ways because
the slope is fragile at n~40 and an object spread of only ~2 cm: least squares, least squares without episodes whose
hand is more than 8 cm (horizontally) from the demonstrated grasp point, and Theil-Sen; plus a bootstrap 95% interval.
  python ~/vla_lab_runs/scripts/grasp_tracking.py > ~/vla_lab_runs/logs/grasp_tracking.txt
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
from scipy.stats import theilslopes
rng = np.random.default_rng(0)


def fit(rows, ax):
    x = np.array([r["obj0_xy"][ax] for r in rows]); y = np.array([r["hand_xy"][ax] for r in rows])
    a = np.polyfit(x, y, 1)[0]
    bs = []
    for _ in range(2000):
        k = rng.integers(0, len(x), len(x))
        if x[k].std() > 1e-4:
            bs.append(np.polyfit(x[k], y[k], 1)[0])
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5), theilslopes(y, x)[0]


targets = dg.TARGETS + [(sys.argv[i], sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3], Path(sys.argv[i + 4]).expanduser(), Path(sys.argv[i + 5]).expanduser())
                        for i in range(1, len(sys.argv) - 5, 6)]
print("target | n (unmoved) | axis | slope OLS [95% bootstrap] | Theil-Sen | OLS without hand >8 cm away (n) | sd of hand error (cm)")
for (label, task, obj, which, er, dd) in targets:
    o = dg.analyse(label, task, obj, which, er, dd)
    rows = [r for r in o["rows"] if r["src"] != "demo" and r["obj_moved_before"] < 0.01]
    near = [r for r in rows if r["err_xy"] < 0.08]
    for ax, name in ((0, "x"), (1, "y")):
        a, lo, hi, ts = fit(rows, ax); b = fit(near, ax)[0] if len(near) >= 5 else float("nan")
        sd = 100 * np.std([r["err"][ax] for r in near])
        print(f"{label} | {len(rows)} | {name} | {a:+.2f} [{lo:+.2f}, {hi:+.2f}] | {ts:+.2f} | {b:+.2f} ({len(near)}) | {sd:.1f}")
