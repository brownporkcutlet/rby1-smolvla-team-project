"""Stage-1 table for any model: successes and failure stages of the listed tasks, next to the models it is compared with.

  python stage_table.py <name> "<T2 T3 T9 T10>" <reference tag> <minimum sum>  > ../logs/<name>_stage1.md
The last line states the verdict of the rule fixed beforehand in logs/predictions_resume_1207.md:
the sum over the listed tasks must be >= <minimum sum> (the reference model's sum is printed next to it).
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path.home() / "vla_lab_runs"
sys.path.insert(0, str(Path.home() / "lightwheel_rby1_transfer/vla_lab/scripts"))
import failure_analysis as fa  # noqa: E402

NAME, TASKS, REF, MIN = sys.argv[1], sys.argv[2].split(), sys.argv[3], int(sys.argv[4])
STAGES = ["approach", "grasp", "transport", "place", "timeout"]


def one(tag, T):
    d = RUNS / tag / T
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    st = collections.Counter()
    for f in sorted(d.glob("episode_seed*.npz")):
        z = np.load(f)
        if not bool(z["success"]):
            tr = [json.loads(x) for x in z["trace"]]
            marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
            st[fa.classify(T, tr, marks)[0] if tr else "approach"] += 1
    return s["successes"], "/".join(str(st.get(k, 0)) for k in STAGES)


me = f"eval_{NAME}_r1"
tags = ["eval_baseline_r1", "eval_baseline_r2", "eval_combo_r1", "eval_combo_r2", "eval_combo_r3", "eval_f2vlm_r1", "eval_f3_r1",
        "eval_f4_r1", "eval_m3_r1", "eval_f5_r1", "eval_f6_r1"]
tags = [t for t in tags if t != me and (RUNS / t).is_dir()] + [me]
rows = {t: {T: one(t, T) for T in TASKS} for t in tags}
print("| 평가 | " + " | ".join(TASKS) + " | 합계 |\n|---|" + "---|" * (len(TASKS) + 1))
tot = {}
for t, r in rows.items():
    if all(r[T] for T in TASKS):
        tot[t] = sum(r[T][0] for T in TASKS)
    print(f"| {t} | " + " | ".join(f"{r[T][0]} ({r[T][1]})" if r[T] else "-" for T in TASKS) + f" | {tot.get(t, '-')} |")
print("\n괄호 안은 실패 단계 approach/grasp/transport/place/timeout.")
if me in tot:
    print(f"\n{NAME}: {' + '.join(TASKS)} 합계 {tot[me]}. 기준 {MIN} 이상 (비교 모델 {REF}: {tot.get(REF, '미완')}) → {'통과' if tot[me] >= MIN else '통과 못 함'}")
