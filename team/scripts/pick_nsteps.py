"""Plan 52-14 A1: where do the gripper commands of the 800 training demonstrations fall relative to the re-planning boundary?
For each candidate n_action_steps n, the share of demonstrations (per task) in which a boundary (a multiple of n) comes
1..W steps after a gripper command, i.e. the new plan starts while the fingers have only just begun to move.
  python pick_nsteps.py > ../logs/pick_nsteps.md        (CPU only, reads the merged dataset's actions)"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd

D = Path.home() / "datasets/vla_lab_exp/merged/RBY1-T1-T10-demo800"
df = pd.concat([pd.read_parquet(f, columns=["action", "frame_index", "episode_index", "task_index"]) for f in sorted(glob.glob(str(D / "data/*/*.parquet")))])
tasks = pd.read_parquet(D / "meta/tasks.parquet")
CAND = [25, 30, 35, 40, 45, 50]

eps = {}
for (ti, ei), g in df.groupby(["task_index", "episode_index"], sort=True):
    g = g.sort_values("frame_index"); a = np.stack(g["action"].values)
    ev = []                                   # (step, hand, kind)
    for col, hand in ((14, "R"), (15, "L")):
        c = a[:, col] <= 0.5
        for s in np.flatnonzero(np.diff(c.astype(int)) != 0) + 1:
            ev.append((int(s), hand, "C" if c[s] else "O"))
    eps.setdefault(int(ti), []).append(sorted(ev))

def age_hit(steps, n, lo, hi):               # is some command lo..hi steps old at a boundary?
    return any(lo <= (-s) % n <= hi and (-s) % n != 0 or (lo <= n and (-s) % n == 0 and lo <= n <= hi) for s in steps)

def share(E, n, kind, lo, hi, first_only=False):
    k = 0
    for ev in E:
        st = [s for s, h, kd in ev if kd == kind]
        if first_only: st = st[:1]
        k += any(lo <= ((n - s % n) % n or n) <= hi for s in st)
    return k / len(E)

print("# 재계획 경계와 시범의 그리퍼 명령 시점 (52-14 A1, demo800 의 800개 시범)\n")
print("칸 = 그 과제 시범 가운데, 경계(n 의 배수 step)가 그리퍼 명령 뒤 1~W step 안에 오는 시범의 비율(%). 낮을수록 좋다.\n")
names = {}
print("| task_index | 지시문 | 시범 | 닫기 명령 step (첫 번째: 중앙값 [최소~최대]) | 닫기 명령 수 / 시범 | 열기 명령 step (첫 번째) |\n|---|---|---|---|---|---|")
for ti, E in sorted(eps.items()):
    row = tasks[tasks["task_index"] == ti]
    txt = str(row.index[0]) if len(row) else "?"
    fc = [next(s for s, h, k in ev if k == "C") for ev in E if any(k == "C" for _, _, k in ev)]
    fo = [next(s for s, h, k in ev if k == "O") for ev in E if any(k == "O" for _, _, k in ev)]
    print(f"| {ti} | {txt[:60]} | {len(E)} | {np.median(fc):.0f} [{min(fc)}~{max(fc)}] | {np.mean([sum(k == 'C' for _, _, k in ev) for ev in E]):.1f} | {np.median(fo):.0f} [{min(fo)}~{max(fo)}] |")
for title, kind, lo, hi, first in (("첫 닫기 명령, 나이 1~5 step", "C", 1, 5, True), ("모든 닫기 명령, 나이 1~5 step", "C", 1, 5, False),
                                   ("첫 닫기 명령, 나이 1~10 step", "C", 1, 10, True), ("모든 닫기 명령, 나이 1~10 step", "C", 1, 10, False),
                                   ("모든 열기 명령, 나이 1~5 step", "O", 1, 5, False)):
    print(f"\n## {title}\n\n| n | " + " | ".join(f"task {ti}" for ti in sorted(eps)) + " | 10개 평균 | 최대 |\n|---|" + "---|" * (len(eps) + 2))
    for n in CAND:
        v = [100 * share(eps[ti], n, kind, lo, hi, first) for ti in sorted(eps)]
        print(f"| {n} | " + " | ".join(f"{x:.0f}" for x in v) + f" | {np.mean(v):.1f} | {max(v):.0f} |")
