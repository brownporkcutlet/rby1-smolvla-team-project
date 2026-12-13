"""F4 stage-1 verdict table: T2, T3, T9, T10 (50 public seeds each).
Rule fixed in logs/predictions_resume_1207.md: PASS if the four-task sum is >= 86 AND not lower than the four-task sum of the
500-demonstration model with the same training setting (F2 or F3, named in logs/f4_setting.txt).
  python f4_stage1.py > ../logs/f4_stage1.md
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path.home() / "vla_lab_runs"
sys.path.insert(0, str(Path.home() / "lightwheel_rby1_transfer/vla_lab/scripts"))
import failure_analysis as fa  # noqa: E402

TASKS = ["T2", "T3", "T9", "T10"]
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


tags = ["eval_combo_r1", "eval_combo_r2", "eval_combo_r3", "eval_f2vlm_r1", "eval_f3_r1", "eval_f4_r1"]
rows = {t: {T: one(t, T) for T in TASKS} for t in tags}
print("| 평가 | " + " | ".join(TASKS) + " | 네 task 합계 |\n|---|" + "---|" * 5)
tot = {}
for t, r in rows.items():
    done = all(r[T] for T in TASKS)
    if done:
        tot[t] = sum(r[T][0] for T in TASKS)
    print(f"| {t} | " + " | ".join(f"{r[T][0]} ({r[T][1]})" if r[T] else "-" for T in TASKS) + f" | {tot.get(t, '-')} |")
print("\n괄호 안은 실패 단계 approach/grasp/transport/place/timeout.")
sf = RUNS / "logs/f4_setting.txt"
setting = sf.read_text().split()[0] if sf.exists() else "?"
ref = {"f2": "eval_f2vlm_r1", "f3": "eval_f3_r1"}.get(setting)
if "eval_f4_r1" in tot:
    f4 = tot["eval_f4_r1"]
    if ref in tot:
        ok = f4 >= 86 and f4 >= tot[ref]
        print(f"\nF4 (설정 {setting}, 시범 700개): 네 task 합계 {f4}. 통과선 86, 같은 설정의 500개 모델({ref}) {tot[ref]} → {'통과' if ok else '통과 못 함'}")
    else:
        print(f"\nF4 (설정 {setting}, 시범 700개): 네 task 합계 {f4}. 통과선 86: {'충족' if f4 >= 86 else '미달'}. 같은 설정의 500개 모델({ref})의 네 task 가 아직 다 끝나지 않아 두 번째 조건은 판정 보류.")
