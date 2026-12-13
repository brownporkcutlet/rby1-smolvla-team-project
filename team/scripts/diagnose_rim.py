"""H6 gate 1 (records only): how do the bowl-rim grasps of T2 (3 mm bite) and T1 (12 mm) fail?

  nice -n 19 python ~/vla_lab_runs/scripts/diagnose_rim.py > ~/vla_lab_runs/logs/h6_rim_records.txt

For every evaluation episode: the first sustained close of the left gripper = the bowl grasp. Groups:
  held      the bowl is lifted >= 3 cm and is still held when the gripper next opens (or the episode ends)
  dropped   lifted >= 3 cm, then the bowl moves more than 3 cm relative to the hand while the gripper command is
            still closed (lost during lift / transport)
  not lifted  the gripper closed, the bowl never rose 3 cm
Measured at the close: hand height relative to the bowl's rim top (negative = TCP below the rim top = how deep the
fingers bite), the same relative to the demonstrations, the horizontal hand position relative to the demonstrated
grasp point split into "across the rim" (robot x: the demonstrations pinch the rim nearest the robot) and "along the
rim" (y), the measured gripper opening while closed (1 = fully open, 0 = closed on nothing), and for dropped bowls
when and how high.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg

RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"
H = {}
for t in ("T1", "T2"):
    m = json.loads((dg.REPO / f"environments/T{int(t[1:]):02d}.json").read_text())
    e = next(o for o in m["objects"] if o["name"] == "bowl")
    H[t] = (e["aabb"][1][2] - e["aabb"][0][2], e["aabb"][1][0] - e["aabb"][0][0])
med = lambda v: (f"{np.median(v):+.1f} [{np.min(v):+.1f}..{np.max(v):+.1f}]" if len(v) else "-")


def episodes(tag, task):
    out = []
    for e in dg.load_eval(RUNS / tag, task, "bowl", "first"):
        if not e["close"]:
            out.append(dict(seed=e["seed"], grp="never closed", src=e["src"], stage=e["stage"])); continue
        i, h, j = e["close"]
        z0 = e["obj"][0, 2]; top = e["obj"][i, 2] + H[task][0] / 2
        rise = e["obj"][i:, 2] - e["obj"][i, 2]
        upto = min(j, e["n"])
        peak = float(rise[: upto - i].max()) if upto > i else 0.0
        k_peak = int(np.argmax(rise[: upto - i])) if upto > i else 0
        end_rise = float(rise[upto - i - 1]) if upto > i else 0.0
        tcp = e["tcp"][h]
        off = e["obj"][i:upto] - tcp[i:upto]                     # bowl relative to the hand while the gripper is commanded closed
        fall = None
        if peak < 0.03:
            grp = "not lifted"
        else:
            k0 = int(np.argmax(rise[: upto - i] >= 0.03))           # the bowl is up: reference offset in the hand
            dev = np.linalg.norm(off[k0:] - off[k0], axis=1)
            lost = np.nonzero(dev > 0.03)[0]
            if len(lost):
                grp = "dropped"; fall = k0 + int(lost[0])           # the bowl left the hand before the gripper opened
            else:
                grp = "held"
        out.append(dict(seed=e["seed"], grp=grp, src=e["src"], stage=e["stage"], close=i, bite=100 * (top - tcp[i, 2]), dx=100 * (tcp[i, 0] - e["obj"][i, 0]), dy=100 * (tcp[i, 1] - e["obj"][i, 1]),
                        opening=float(np.median(e["opening"][h][min(i + 15, upto - 1):upto])) if upto - i > 16 else float(e["opening"][h][min(i + 5, e["n"] - 1)]),
                        peak=100 * peak, fall_after=(fall if fall is not None else -1), moved=100 * float(np.linalg.norm(e["obj"][i, :2] - e["obj"][0, :2])),
                        hold_steps=upto - i))
    return out


def demos(task):
    out = []
    for e in dg.load_demos(DATA / task, task, "bowl", "first"):
        if not e["close"]:
            continue
        i, h, j = e["close"]; top = e["obj"][i, 2] + H[task][0] / 2; tcp = e["tcp"][h]
        upto = min(j, e["n"])
        out.append(dict(bite=100 * (top - tcp[i, 2]), dx=100 * (tcp[i, 0] - e["obj"][i, 0]), dy=100 * (tcp[i, 1] - e["obj"][i, 1]),
                        opening=float(np.median(e["opening"][h][min(i + 15, upto - 1):upto])), close=i))
    return out


for task in ("T2", "T1"):
    D = demos(task)
    print(f"\n## {task}: bowl {100*H[task][1]:.1f} cm wide, {100*H[task][0]:.1f} cm tall")
    print(f"demonstrations ({len(D)}): fingers below the rim top at the close (cm) {med([d['bite'] for d in D])}; hand minus bowl centre across the rim (x) {med([d['dx'] for d in D])}, along (y) {med([d['dy'] for d in D])}; "
          f"gripper opening while holding {np.median([d['opening'] for d in D]):.2f} [{min(d['opening'] for d in D):.2f}..{max(d['opening'] for d in D):.2f}]; close step {int(np.median([d['close'] for d in D]))}")
    dref = (np.median([d["dx"] for d in D]), np.median([d["dy"] for d in D]), np.median([d["bite"] for d in D]))
    for tag in ("eval_baseline_r1", "eval_combo_r1"):
        E = episodes(tag, task)
        print(f"\n{tag} {task}: success {sum(e['src']=='ok' for e in E)}/50; failure stages {dict((s, sum(e['stage']==s for e in E)) for s in sorted(set(e['stage'] for e in E)) if s)}")
        print("| group | n | of them successful | bite below rim top (cm) | bite minus demonstration | across the rim: hand minus demonstration (cm) | along the rim (cm) | opening while closed | bowl pushed before the close (cm) | peak rise (cm) | fell: steps after the close |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for g in ("held", "dropped", "not lifted", "never closed"):
            R = [e for e in E if e["grp"] == g]
            if not R:
                continue
            if g == "never closed":
                print(f"| {g} | {len(R)} | {sum(e['src']=='ok' for e in R)} | | | | | | | | |"); continue
            fa = [e["fall_after"] for e in R if e["fall_after"] >= 0]
            print(f"| {g} | {len(R)} | {sum(e['src']=='ok' for e in R)} | {med([e['bite'] for e in R])} | {med([e['bite'] - dref[2] for e in R])} | {med([e['dx'] - dref[0] for e in R])} | {med([e['dy'] - dref[1] for e in R])} | "
                  f"{np.median([e['opening'] for e in R]):.2f} [{min(e['opening'] for e in R):.2f}..{max(e['opening'] for e in R):.2f}] | {np.median([e['moved'] for e in R]):.1f} | {med([e['peak'] for e in R])} | {(str(int(np.median(fa))) + ' [' + str(min(fa)) + '..' + str(max(fa)) + ']') if fa else '-'} |")
        # does the bite depth separate the outcome?
        ok = [e for e in E if e["grp"] in ("held",)]; bad = [e for e in E if e["grp"] in ("dropped", "not lifted")]
        if ok and bad:
            b_ok = np.array([e["bite"] for e in ok]); b_bad = np.array([e["bite"] for e in bad])
            ex = lambda R: np.array([np.hypot(e["dx"] - dref[0], e["dy"] - dref[1]) for e in R])
            for lo, hi in ((-9, 0.0), (0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 9)):
                a = int(((b_ok >= lo) & (b_ok < hi)).sum()); b = int(((b_bad >= lo) & (b_bad < hi)).sum())
                print(f"   bite {lo:+.1f}..{hi:+.1f} cm: held {a}, lost or not lifted {b}")
            for lo, hi in ((0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 99)):
                a = int(((ex(ok) >= lo) & (ex(ok) < hi)).sum()); b = int(((ex(bad) >= lo) & (ex(bad) < hi)).sum())
                print(f"   horizontal distance from the demonstrated grasp point {lo:.0f}..{hi:.0f} cm: held {a}, lost or not lifted {b}")
            dxs = lambda R: np.array([e["dx"] - dref[0] for e in R])
            for lo, hi in ((-99, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 99)):
                a = int(((dxs(ok) >= lo) & (dxs(ok) < hi)).sum()); b = int(((dxs(bad) >= lo) & (dxs(bad) < hi)).sum())
                print(f"   across the rim (x; negative = toward the robot, outside the bowl; positive = toward the bowl centre) {lo:+.1f}..{hi:+.1f} cm: held {a}, lost or not lifted {b}")
