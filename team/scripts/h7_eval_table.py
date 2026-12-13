"""H7 gate 2 table for T3 (50 public seeds): control model vs H7 model, same definitions as the earlier T3 numbers
(diagnose_grasp.analyse: hand error = hand minus object at the close, against the baseline demonstrations' grasp point).
  python h7_eval_table.py [control_tag] [h7_tag]          default: eval_diagS0_r1 eval_diagH7_r1
Verdict rule (fixed in logs/predictions_h7_recovery.md): PASS if T3 successes are >= 8 higher AND "within 2.5 cm at the close" is >= 10 higher.
"""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
fa = dg.fa
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab/T3"
med = lambda v, f="{:.1f}": "-" if not len(v) else f.format(float(np.median(v)))
rng3 = lambda v, f="{:.1f}": "-" if not len(v) else f"{f.format(float(np.median(v)))} [{f.format(float(np.percentile(v, 10)))}..{f.format(float(np.percentile(v, 90)))}]"


def one(tag):
    root = RUNS / tag
    summ = json.loads((root / "T3/summary.json").read_text()); stages = collections.Counter(); ncl = {}
    for f in sorted((root / "T3").glob("episode_seed*.npz")):
        z = np.load(f); seed = int(f.stem.replace("episode_seed", "")); a = z["actions"]
        ncl[seed] = sum(h == "left" for _, h, _ in dg.sustained_closes(np.c_[a[:, 14] > 0.5, a[:, 15] > 0.5]))
        if not bool(z["success"]):
            tr = [json.loads(x) for x in z["trace"]]; marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
            stages[fa.classify("T3", tr, marks)[0] if tr else "approach"] += 1
    o = dg.analyse("T3", "T3", "ketchup", "first", root, DATA)
    demos = [e for e in dg.load_demos(DATA, "T3", "ketchup", "first") if e["close"]]
    ref0 = np.mean([dg.rel(e, e["close"][0]) for e in demos], axis=0)
    rows = {r["seed"]: r for r in o["rows"] if r["src"] != "demo"}
    eps = {e["seed"]: e for e in dg.load_eval(root, "T3", "ketchup", "first")}
    pre, at, late_pre = [], [], []
    for s, r in rows.items():
        e = eps[s]; i = r["close"]
        herr = lambda t: 100 * float(np.linalg.norm((dg.rel(e, t) - ref0)[:2]))
        r["err_close_cm"] = herr(i)
        if i > 50:      # the hand is still above the bottle at the second inference step
            r["err_45_50_cm"] = float(np.mean([herr(t) for t in range(45, 51)])); pre.append(r["err_45_50_cm"]); at.append(r["err_close_cm"])
            r["z_45_50_cm"] = 100 * float(np.mean([(dg.rel(e, t) - ref0)[2] for t in range(45, 51)]))
    R = list(rows.values())
    return dict(tag=tag, succ=summ["successes"], n=summ["episodes"], stages=dict(stages), n_close=len(R), never=summ["episodes"] - len(R),
                in25=sum(r["err_xy"] < 0.025 for r in R), lifted=sum(r["grp"] == "lifted" for r in R), err_close=[100 * r["err_xy"] for r in R],
                close=[r["close"] for r in R], early=sum(r["close"] < 60 for r in R), pushed=sum(r["obj_moved_before"] > 0.01 for r in R),
                pre=pre, at=at, zpre=[r["z_45_50_cm"] for r in R if "z_45_50_cm" in r], improved=sum(a < p - 0.5 for p, a in zip(pre, at)), worse=sum(a > p + 0.5 for p, a in zip(pre, at)),
                ncl=ncl, multi=sum(v >= 2 for v in ncl.values()), zero=sum(v == 0 for v in ncl.values()),
                late_in25=sum(r["err_xy"] < 0.025 for r in R if r["close"] >= 60), late_n=sum(r["close"] >= 60 for r in R),
                late_lift=sum(r["grp"] == "lifted" for r in R if r["close"] >= 60))


ctag = sys.argv[1] if len(sys.argv) > 1 else "eval_diagS0_r1"; htag = sys.argv[2] if len(sys.argv) > 2 else "eval_diagH7_r1"
A, B = one(ctag), one(htag)
print(f"| 측정 (T3, 공개 seed 50회, n_action_steps 50) | 대조 ({ctag}) | H7 ({htag}) |\n|---|---|---|")
row = lambda name, f: print(f"| {name} | {f(A)} | {f(B)} |")
row("**성공**", lambda x: f"**{x['succ']}/{x['n']}**")
row("실패 단계 approach / grasp / transport / place / timeout", lambda x: " / ".join(str(x["stages"].get(k, 0)) for k in ("approach", "grasp", "transport", "place", "timeout")))
row("**닫는 순간 손이 2.5cm 안** (닫은 episode 수)", lambda x: f"**{x['in25']}** ({x['n_close']})")
row("첫 파지로 병이 3cm 이상 들림", lambda x: f"{x['lifted']}/{x['n_close']}")
row("닫는 순간 수평 오차: 중앙값 [10~90%] (cm)", lambda x: rng3(x["err_close"]))
row("닫기 명령 step: 중앙값 [10~90%]", lambda x: rng3(x["close"], "{:.0f}"))
row("step 60 전에 닫은 episode (옛 타이밍)", lambda x: f"{x['early']}/{x['n_close']}")
row("step 60 이후에 닫은 episode 중: 2.5cm 안 / 들림", lambda x: f"{x['late_in25']}/{x['late_n']} / {x['late_lift']}/{x['late_n']}")
row("step 50 을 넘겨 닫은 episode 의 수평 오차: step 45~50 평균 → 닫는 순간, 중앙값 (cm)", lambda x: f"{med(x['pre'])} → {med(x['at'])} (n={len(x['pre'])})")
row("그 episode 중 오차가 0.5cm 넘게 줄어듦 / 늘어남", lambda x: f"{x['improved']} / {x['worse']}")
row("step 45~50 의 손 높이 (잡는 높이 위, cm 중앙값)", lambda x: med(x["zpre"]))
row("닫기 전에 병이 1cm 넘게 밀림", lambda x: f"{x['pushed']}/{x['n_close']}")
row("왼손 그리퍼 닫기 횟수: 0회 / 2회 이상인 episode", lambda x: f"{x['zero']} / {x['multi']}")
ds, di = B["succ"] - A["succ"], B["in25"] - A["in25"]
print(f"\n판정(사전 고정: 성공 +8 이상 그리고 2.5cm 안 +10 이상): 성공 {ds:+d}, 2.5cm 안 {di:+d} → {'통과' if ds >= 8 and di >= 10 else '통과 못 함'}")
strip = lambda x: {k: v for k, v in x.items() if k not in ("ncl",)}
print("RAW", json.dumps({"control": strip(A), "h7": strip(B)}, default=float))
