"""demo700 stage 1 verdict table: T2, T3, T9, T10 (50 public seeds each) against the final model's rounds.
Rule fixed in logs/predictions_demo700.md: PASS if the four-task sum is >= the final model's round mean + 16.
  python demo700_stage1.py > ../logs/demo700_stage1.md"""
import json, sys, collections
from pathlib import Path
import numpy as np
RUNS = Path.home() / "vla_lab_runs"; sys.path.insert(0, str(Path.home() / "lightwheel_rby1_transfer/vla_lab/scripts"))
import failure_analysis as fa
TASKS = ["T2", "T3", "T9", "T10"]; STAGES = ["approach", "grasp", "transport", "place", "timeout"]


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


rows = {tag: {T: one(tag, T) for T in TASKS} for tag in ("eval_combo_r1", "eval_combo_r2", "eval_combo_r3", "eval_demo700_r1")}
print("| 평가 | " + " | ".join(TASKS) + " | 네 task 합계 |\n|---|" + "---|" * 5)
full = []
for tag, r in rows.items():
    done = all(r[T] for T in TASKS); tot = sum(r[T][0] for T in TASKS if r[T])
    if done and tag.startswith("eval_combo"): full.append(tot)
    print(f"| {tag} | " + " | ".join(f"{r[T][0]} ({r[T][1]})" if r[T] else "-" for T in TASKS) + f" | {tot if done else str(tot) + ' (일부)'} |")
print("\n괄호 안은 실패 단계 approach/grasp/transport/place/timeout.")
d = rows["eval_demo700_r1"]
if all(d[T] for T in TASKS) and full:
    tot = sum(d[T][0] for T in TASKS); ref = float(np.mean(full))
    print(f"\n결합 모델의 회차 평균(끝난 {len(full)}회: {full}) = {ref:.1f}. demo700 = {tot}. 차이 {tot - ref:+.1f} (기준 +16 이상) → {'통과' if tot - ref >= 16 else '통과 못 함'}")
