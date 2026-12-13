"""H5 verdict numbers for T3: baseline model vs the model trained with 100 T3 demonstrations.
  python h5_t3_eval.py [eval_t3x100_r1]   -> prints a markdown block (success, failure stages, hand-error sd, slope, yaw bins)
"""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
import layout_randomization as lr
fa = dg.fa
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab/T3"
meta = json.loads((dg.REPO / "environments/T03.json").read_text()); spec = meta["randomization"]
rng = np.random.default_rng(0)
fold = lambda y: (y + 90.0) % 180.0 - 90.0
yaw_of = lambda s: fold(lr.sample(spec, np.random.default_rng(s), meta=meta)["ketchup"]["yaw_deg"])


def one(tag):
    root = RUNS / tag
    summ = json.loads((root / "T3/summary.json").read_text())
    stages = collections.Counter()
    for f in sorted((root / "T3").glob("episode_seed*.npz")):
        z = np.load(f)
        if not bool(z["success"]):
            tr = [json.loads(x) for x in z["trace"]]; marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
            stages[fa.classify("T3", tr, marks)[0]] += 1
    o = dg.analyse("T3", "T3", "ketchup", "first", root, DATA)
    rows = [r for r in o["rows"] if r["src"] != "demo"]
    un = [r for r in rows if r["obj_moved_before"] < 0.01]; near = [r for r in un if r["err_xy"] < 0.08]
    x = np.array([r["obj0_xy"][1] for r in un]); y = np.array([r["hand_xy"][1] for r in un])
    a = np.polyfit(x, y, 1)[0]; bs = []
    for _ in range(2000):
        k = rng.integers(0, len(x), len(x))
        if x[k].std() > 1e-4: bs.append(np.polyfit(x[k], y[k], 1)[0])
    bins = []
    for lo in range(-90, 90, 30):
        rr = [r for r in rows if lo <= yaw_of(r["seed"]) < lo + 30]
        bins.append((lo, len(rr), sum(r["grp"] == "lifted" for r in rr), float(np.median([100 * r["err"][1] for r in rr])) if rr else float("nan"),
                     float(np.median([100 * r["err_xy"] for r in rr])) if rr else float("nan")))
    return dict(tag=tag, succ=summ["successes"], n=summ["episodes"], stages=dict(stages), n_grasp=len(rows), lifted=sum(r["grp"] == "lifted" for r in rows),
                n_un=len(un), sd_y=100 * np.std([r["err"][1] for r in un]), sd_y_trim=100 * np.std([r["err"][1] for r in near]), n_near=len(near),
                sd_x=100 * np.std([r["err"][0] for r in un]), slope=a, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                exy_med=float(np.median([100 * r["err_xy"] for r in rows])), in25=sum(r["err_xy"] < 0.025 for r in rows), bins=bins)


new = sys.argv[1] if len(sys.argv) > 1 else "eval_t3x100_r1"
A, B = one("eval_baseline_r1"), one(new)
print(f"| 측정 (T3, 50회) | baseline 모델 | H5 모델 ({new}) |\n|---|---|---|")
print(f"| 성공 | {A['succ']}/{A['n']} | {B['succ']}/{B['n']} |")
for st in ("approach", "grasp", "transport", "place", "timeout"):
    print(f"| 실패 단계: {st} | {A['stages'].get(st, 0)} | {B['stages'].get(st, 0)} |")
print(f"| 첫 파지로 병이 3cm 이상 들림 | {A['lifted']}/{A['n_grasp']} | {B['lifted']}/{B['n_grasp']} |")
print(f"| 좌우 손 오차 표준편차 (밀리지 않은 episode, 빼지 않음) | {A['sd_y']:.1f}cm (n={A['n_un']}) | {B['sd_y']:.1f}cm (n={B['n_un']}) |")
print(f"| 같은 값, 손이 8cm 넘게 떨어진 것 제외 | {A['sd_y_trim']:.1f}cm (n={A['n_near']}) | {B['sd_y_trim']:.1f}cm (n={B['n_near']}) |")
print(f"| 앞뒤 손 오차 표준편차 | {A['sd_x']:.1f}cm | {B['sd_x']:.1f}cm |")
print(f"| 수평 오차 중앙값 / 2.5cm 미만 횟수 | {A['exy_med']:.1f}cm / {A['in25']} | {B['exy_med']:.1f}cm / {B['in25']} |")
print(f"| 좌우 추종 기울기 [95% 구간] (참고) | {A['slope']:+.2f} [{A['lo']:+.2f}, {A['hi']:+.2f}] | {B['slope']:+.2f} [{B['lo']:+.2f}, {B['hi']:+.2f}] |")
print("\n| 병 각도 구간 (180도 주기) | baseline: 횟수 / 들림 / 좌우 오차 중앙값 / 수평 오차 중앙값 | H5 모델: 횟수 / 들림 / 좌우 오차 / 수평 오차 |\n|---|---|---|")
for a, b in zip(A["bins"], B["bins"]):
    print(f"| {a[0]:+d}..{a[0]+30:+d} | {a[1]} / {a[2]} / {a[3]:+.1f} / {a[4]:.1f}cm | {b[1]} / {b[2]} / {b[3]:+.1f} / {b[4]:.1f}cm |")
print("RAW", json.dumps({"baseline": {k: v for k, v in A.items() if k != "bins"}, "new": {k: v for k, v in B.items() if k != "bins"}}, default=float))
