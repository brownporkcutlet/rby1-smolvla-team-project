"""Push diagnosis (records only): is the hand off at the close because it pushed the object while approaching?

  nice -n 19 python ~/vla_lab_runs/scripts/diagnose_push.py > ~/vla_lab_runs/logs/push_diagnosis.txt

Evaluations: eval_baseline_r1/r2 and eval_combo_r1/r2 (50 public seeds each). Targets: the grasp of each object below.
Per episode, with i = the step where the grasping hand's gripper command closes (first sustained close; for a second
object the close nearest to it):
  push        horizontal distance of the object from its initial position at step i
  t3          first step (<= i) where the object is more than 3 mm from its initial position
  err_init    hand position at step i relative to the demonstrated grasp point on the object's INITIAL position
  err_now     the same relative to the object's position at step i  (err_now = err_init - push vector)
Classes: A pushed > 1 cm before the close; B not pushed, |err_now| > 2.5 cm; C not pushed, within 2.5 cm.
A is split by where the hand was when the push began: A1 hand within 2.5 cm of the demonstrated grasp point
(a well-aimed approach that still touched the object), A2 hand further away (the push follows from a wrong aim).
"""
import json, sys, collections
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg

RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"; EXP = Path.home() / "datasets/vla_lab_exp"
TARGETS = [("T3 케첩", "T3", "ketchup", "first"), ("T10 수프 캔", "T10", "alphabet_soup", "first"), ("T10 토마토 소스", "T10", "tomato_sauce", "nearest"),
           ("T2 그릇", "T2", "bowl", "first"), ("T9 그릇", "T9", "bowl", "first"), ("T1 그릇", "T1", "bowl", "first"), ("T8 그릇", "T8", "middle_bowl", "first"), ("T7 그릇", "T7", "bowl", "nearest")]
MODELS = [("baseline", ["eval_baseline_r1", "eval_baseline_r2"], {}), ("결합 모델", ["eval_combo_r1", "eval_combo_r2"], {"T7": EXP / "T7_grasp55"})]
med = lambda v, f="{:+.1f}": (f.format(float(np.median(v))) if len(v) else "-")


def demo_ref(task, obj, which, folder):
    D = [e for e in dg.load_demos(folder, task, obj, which) if e["close"]]
    ref = np.mean([e["tcp"][e["close"][1]][e["close"][0]] - e["obj"][e["close"][0]] for e in D], axis=0)
    moved = [100 * float(np.linalg.norm(e["obj"][e["close"][0], :2] - e["obj"][0, :2])) for e in D]
    zc = float(np.mean([e["tcp"][e["close"][1]][e["close"][0], 2] for e in D]))      # absolute hand height at the demonstrated close
    out = dict(ref=ref, zc=zc, n=len(D), moved_max=max(moved), opening_hold=float(np.median([np.median(e["opening"][e["close"][1]][e["close"][0] + 15:e["close"][2]]) for e in D if e["close"][2] - e["close"][0] > 16])))
    # approach of the demonstrations: where the hand is 5, 10, 20 steps before the close, relative to the grasp pose
    for k in (5, 10, 20, 30):
        v = [e["tcp"][e["close"][1]][max(e["close"][0] - k, 0)] - e["tcp"][e["close"][1]][e["close"][0]] for e in D]
        out[f"pre{k}"] = (100 * float(np.median([np.linalg.norm(x[:2]) for x in v])), 100 * float(np.median([x[2] for x in v])))
    arr = [e["close"][0] for e in D]; out["close_step"] = int(np.median(arr))
    dwell = []
    for e in D:
        i, h, _ = e["close"]; a = i
        while a > 0 and np.linalg.norm(e["tcp"][h][a - 1] - e["tcp"][h][i]) < 0.005: a -= 1
        dwell.append(i - a)
    out["dwell"] = int(np.median(dwell))
    return out


def closing_axis(e, t, h):
    """unit vector (robot frame, horizontal) along which the fingers close, from the commanded joints at step t"""
    q = dg.MODEL.q_from_dict({n: float(v) for n, v in zip(dg.ARM14, e["act"][t, :14])}); dg.MODEL.fk(q)
    x = dg.MODEL.pose(h).rotation[:2, 0]
    return x / (np.linalg.norm(x) + 1e-9)


def episode(e, ref, zc):
    if not e["close"]:
        return dict(cls="never closed", src=e["src"], stage=e["stage"], seed=e["seed"])
    i, h, j = e["close"]; obj = e["obj"]; tcp = e["tcp"][h]; other = e["tcp"]["right" if h == "left" else "left"]
    d = np.linalg.norm(obj[:i + 1, :2] - obj[0, :2], axis=1)
    push = float(d[i]); mv = np.flatnonzero(d > 0.003)
    err_init = tcp[i, :2] - obj[0, :2] - ref[:2]; err_now = tcp[i, :2] - obj[i, :2] - ref[:2]
    r = dict(src=e["src"], stage=e["stage"], seed=e["seed"], close=i, push=100 * push, err_init=100 * float(np.linalg.norm(err_init)), err_now=100 * float(np.linalg.norm(err_now)),
             err_init_xy=(100 * err_init).tolist(), lifted=bool((obj[i:min(j, e["n"]), 2].max() - obj[i, 2]) >= 0.03) if j > i else False)
    if push > 0.01:
        t = int(mv[0]); off = tcp[t, :2] - obj[0, :2] - ref[:2]
        pv = obj[min(t + 5, i), :2] - obj[0, :2]                          # where the object goes in the first steps of the push
        hand_to_obj = obj[0, :2] - tcp[t, :2]
        ang = float(np.degrees(np.arccos(np.clip(np.dot(pv, hand_to_obj) / (np.linalg.norm(pv) * np.linalg.norm(hand_to_obj) + 1e-9), -1, 1)))) if np.linalg.norm(pv) > 1e-4 else float("nan")
        v = tcp[t] - tcp[max(t - 5, 0)]
        ax = closing_axis(e, t, h); along = float(off @ ax); across = float(off @ np.array([-ax[1], ax[0]]))
        r.update(cls="A1" if np.linalg.norm(off) <= 0.025 else "A2", t3=t, steps_before_close=i - t, off_start=(100 * off).tolist(), off_start_norm=100 * float(np.linalg.norm(off)),
                 along=100 * along, across=100 * across, height_close=100 * float(tcp[i, 2] - zc),
                 height_above_grasp=100 * float(tcp[t, 2] - zc), opening_start=float(e["opening"][h][t]), push_angle=ang,
                 hand_dist=100 * float(np.linalg.norm(tcp[t, :2] - obj[t, :2])), other_dist=100 * float(np.linalg.norm(other[t, :2] - obj[t, :2])),
                 descending=100 * float(-v[2]) / 5, horiz_speed=100 * float(np.linalg.norm(v[:2])) / 5, push_dir=(100 * pv).tolist())
    else:
        r["cls"] = "B" if np.linalg.norm(err_now) > 0.025 else "C"
    return r


def load_eval_act(root, task, obj, which):
    """dg.load_eval plus the commanded actions (for the hand orientation)"""
    eps = dg.load_eval(root, task, obj, which)
    for e in eps:
        e["act"] = np.load(root / task / f"episode_seed{e['seed']}.npz")["actions"]
    return eps


print("# push diagnosis (records only)\n")
ALL = {}
for label, task, obj, which in TARGETS:
    for mname, tags, demo_over in MODELS:
        dref = demo_ref(task, obj, which, demo_over.get(task, DATA / task))
        rows = []
        for tag in tags:
            rows += [episode(e, dref["ref"], dref["zc"]) for e in load_eval_act(RUNS / tag, task, obj, which)]
        ALL[(label, mname)] = (rows, dref)

print("## 1. classes (two evaluations = 100 episodes per cell); success / grasp-stage failure / other failure\n")
print("| target | model | A1 pushed, hand was on target | A2 pushed, hand was off | B not pushed, hand > 2.5 cm off | C not pushed, hand within 2.5 cm | never closed | grasp failures: share with a push (A) | share A1 |")
print("|---|---|---|---|---|---|---|---|---|")
for (label, mname), (rows, dref) in ALL.items():
    def cell(c):
        R = [r for r in rows if r["cls"] == c]
        return f"{sum(r['src']=='ok' for r in R)} / {sum(r['stage']=='grasp' for r in R)} / {sum(r['src']!='ok' and r['stage']!='grasp' for r in R)}"
    gf = [r for r in rows if r["stage"] == "grasp"]; a = sum(r["cls"] in ("A1", "A2") for r in gf); a1 = sum(r["cls"] == "A1" for r in gf)
    print(f"| {label} | {mname} | {cell('A1')} | {cell('A2')} | {cell('B')} | {cell('C')} | {cell('never closed')} | {a}/{len(gf)} ({100*a/max(len(gf),1):.0f}%) | {a1}/{len(gf)} ({100*a1/max(len(gf),1):.0f}%) |")

print("\n## 2. at the close: hand error against the object's initial position, and how far the object was pushed (cm, median [10-90%])\n")
print("| target | model | all: push | all: error vs initial position | all: error vs current position | A: push | A: error vs initial | A: error vs current | lifted by this grasp: A / B / C |")
print("|---|---|---|---|---|---|---|---|---|")
q = lambda v: (f"{np.median(v):.1f} [{np.percentile(v,10):.1f}..{np.percentile(v,90):.1f}]" if len(v) else "-")
for (label, mname), (rows, dref) in ALL.items():
    R = [r for r in rows if r["cls"] != "never closed"]; A = [r for r in R if r["cls"] in ("A1", "A2")]
    lf = lambda c: f"{sum(r['lifted'] for r in R if r['cls'] in c)}/{sum(r['cls'] in c for r in R)}"
    print(f"| {label} | {mname} | {q([r['push'] for r in R])} | {q([r['err_init'] for r in R])} | {q([r['err_now'] for r in R])} | {q([r['push'] for r in A])} | {q([r['err_init'] for r in A])} | {q([r['err_now'] for r in A])} | {lf(('A1','A2'))} / {lf(('B',))} / {lf(('C',))} |")

print("\n## 3. the pushes (class A): when and how they start\n")
print("| target | model | n | steps before the close: median [min..max] | hand offset from the grasp point when the push starts: x / y median (cm) | |offset| median | |offset| along the closing axis / across it: median (cm) | pushes with 2.5-6.5 cm along the closing axis (a finger over the object) | hand height above the demonstrated grasp height when the push starts / at the close (cm) | gripper opening | descending (cm/step) / sideways speed | the other hand nearer (n) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for (label, mname), (rows, dref) in ALL.items():
    A = [r for r in rows if r["cls"] in ("A1", "A2")]
    if not A:
        print(f"| {label} | {mname} | 0 | | | | | | | | |"); continue
    sb = [r["steps_before_close"] for r in A]
    band = sum(2.5 <= abs(r["along"]) <= 6.5 for r in A)
    print(f"| {label} | {mname} | {len(A)} | {int(np.median(sb))} [{min(sb)}..{max(sb)}] | {med([r['off_start'][0] for r in A])} / {med([r['off_start'][1] for r in A])} | {med([r['off_start_norm'] for r in A], '{:.1f}')} | "
          f"{med([abs(r['along']) for r in A], '{:.1f}')} / {med([abs(r['across']) for r in A], '{:.1f}')} | {band}/{len(A)} | "
          f"{med([r['height_above_grasp'] for r in A])} / {med([r['height_close'] for r in A])} | {med([r['opening_start'] for r in A], '{:.2f}')} | {med([r['descending'] for r in A], '{:+.2f}')} / {med([r['horiz_speed'] for r in A], '{:.2f}')} | "
          f"{sum(r['other_dist'] < r['hand_dist'] for r in A)} |")

print("\n## 4. demonstrations: approach and clearance\n")
print("| target | demonstrations | object moved before the close (max, cm) | close step | steps waiting at the grasp pose before closing | hand 30 / 20 / 10 / 5 steps before the close: horizontal distance, height above the grasp pose (cm) | gripper opening while holding (1 = fully open 9 cm) | finger clearance per side from that opening (cm) |")
print("|---|---|---|---|---|---|---|---|")
seen = set()
for (label, mname), (rows, dref) in ALL.items():
    if label in seen: continue
    seen.add(label)
    pre = " / ".join(f"{dref[f'pre{k}'][0]:.1f}, {dref[f'pre{k}'][1]:+.1f}" for k in (30, 20, 10, 5))
    print(f"| {label} | {dref['n']} | {dref['moved_max']:.2f} | {dref['close_step']} | {dref['dwell']} | {pre} | {dref['opening_hold']:.2f} | {(1 - dref['opening_hold']) * 4.5:.1f} |")

json.dump({f"{k[0]}|{k[1]}": v[0] for k, v in ALL.items()}, open(RUNS / "logs/push_diagnosis.json", "w"), default=float)
