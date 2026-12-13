"""Stage-1 verdict table of a full-training condition (F2, F1): T3 and T10, 50 public seeds each, against the final model's rounds.
Rule fixed in logs/predictions_resume_1207.md: PASS if T3 + T10 successes >= 32.
  python stage1_f.py <name: f2vlm | f1fk> > ../logs/<name>_stage1.md"""
import json, sys, collections, csv, glob, os
from pathlib import Path
import numpy as np
RUNS = Path.home() / "vla_lab_runs"; sys.path.insert(0, str(Path.home() / "lightwheel_rby1_transfer/vla_lab/scripts"))
import failure_analysis as fa
name = sys.argv[1]; TASKS = ["T3", "T10"]; STAGES = ["approach", "grasp", "transport", "place", "timeout"]


def one(tag, T):
    d = RUNS / tag / T
    if not (d / "summary.json").exists(): return None
    s = json.loads((d / "summary.json").read_text()); st = collections.Counter()
    for f in sorted(d.glob("episode_seed*.npz")):
        z = np.load(f)
        if not bool(z["success"]):
            tr = [json.loads(x) for x in z["trace"]]; marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
            st[fa.classify(T, tr, marks)[0] if tr else "approach"] += 1
    return s["successes"], "/".join(str(st.get(k, 0)) for k in STAGES)


def vram(tag):
    own = 0
    for f in sorted(glob.glob(str(RUNS / "vram" / f"{tag}_T*.csv"))):
        pidf = f.replace(".csv", ".pid"); pid = open(pidf).read().strip() if os.path.exists(pidf) else ""
        for r in csv.DictReader(open(f)):
            for it in r["processes"].split():
                p, m = it.split(":")
                if p == pid: own = max(own, int(m))
    return own


tags = ["eval_combo_r1", "eval_combo_r2", "eval_combo_r3", f"eval_{name}_r1"]
rows = {t: {T: one(t, T) for T in TASKS} for t in tags}
print(f"| 평가 | T3 | T10 | T3 + T10 |\n|---|---|---|---|")
for t, r in rows.items():
    done = all(r[T] for T in TASKS)
    print(f"| {t} | " + " | ".join(f"{r[T][0]} ({r[T][1]})" if r[T] else "-" for T in TASKS) + f" | {sum(r[T][0] for T in TASKS) if done else '-'} |")
print("\n괄호 안은 실패 단계 approach/grasp/transport/place/timeout.")
d = rows[f"eval_{name}_r1"]
if all(d[T] for T in TASKS):
    tot = sum(d[T][0] for T in TASKS)
    print(f"\n{name}: T3 + T10 = {tot} (통과선 32; 결합 모델 r1 25, r2 12, r3 20) → {'통과' if tot >= 32 else '통과 못 함'}. 평가 프로세스 최대 VRAM {vram('eval_' + name + '_r1')} MiB.")
