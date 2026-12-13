"""T3 / T10: gripper command flips at the start of an action chunk (the policy re-plans every 50 steps).
Reads only the evaluation records (actions, trace). Usage: python t3_t10_chunk.py [tag ...]   (2026-12-12)"""
import json, re, sys
from pathlib import Path
import numpy as np

RUNS = Path.home() / "vla_lab_runs"
TAGS = sys.argv[1:] or ["eval_f3_r1", "eval_f5_r1", "eval_f6_r1", "eval_f10_r1"]
def nsteps(tag):   # n_action_steps of an evaluation: 50 unless the tag says otherwise (eval_f10n40_r1 -> 40)
    m = re.search(r"n(\d+)_r\d+$", tag)
    return int(m.group(1)) if m else 50
LEFT = 15       # action column of the left gripper (> 0.5 = open); the left hand does the T3 grasp and the first T10 grasp


def episodes(tag, task):
    for f in sorted((RUNS / tag / task).glob("episode_seed*.npz")):
        z = np.load(f)
        yield int(f.stem.replace("episode_seed", "")) % 1000, z["actions"], [json.loads(x) for x in z["trace"]], bool(z["success"])


print("## 7. 행동 묶음 경계(50 step 마다 새로 계획)와 그리퍼 명령\n")
print("| 과제 | 모델 | 첫 닫기 명령 step <50 / 50 / 51~60 / >60 | 첫 닫기 뒤 묶음 첫 step(n 의 배수, 185 전)에 '열기' 가 나온 episode | 그 episode 의 성공 | 나머지 episode 의 성공 | 400 step 전 열기 명령 중 묶음 첫 step 에 나온 것 (우연이면 2%) |\n|---|---|---|---|---|---|---|")
for task in ("T3", "T10"):
    for tag in TAGS:
        E = list(episodes(tag, task)); first = []; hit = []; rest = []; nO = nOb = 0; N = nsteps(tag)
        for sd, a, tr, ok in E:
            c = a[:, LEFT] <= 0.5
            t = np.flatnonzero(np.diff(c.astype(int)) != 0) + 1
            f0 = next((int(s) for s in t if c[s]), None); first.append(f0)
            o = [int(s) for s in t if not c[s] and s < 400]; nO += len(o); nOb += sum(s % N == 0 for s in o)
            b = [s for s in o if f0 is not None and s > f0 and s < 185 and s % N == 0]
            (hit if b else rest).append((sd, ok, b))
        fc = [f for f in first if f is not None]
        print(f"| {task} | {tag} (n={N}) | {sum(f < 50 for f in fc)} / {sum(f == 50 for f in fc)} / {sum(50 < f <= 60 for f in fc)} / {sum(f > 60 for f in fc)} | {len(hit)}: "
              + ", ".join(f"{sd}{'✓' if ok else '✗'}" for sd, ok, b in hit) + f" | {sum(ok for _, ok, _ in hit)}/{len(hit)} | {sum(ok for _, ok, _ in rest)}/{len(rest)} | {nOb}/{nO} |")

print("\n## 8. step 50 에서 닫기 명령이 나온 지 몇 step 됐는가 → 새 묶음이 다시 여는가 (모델 합침: " + ", ".join(TAGS[1:]) + ")\n")
print("| 과제 | step 50 에서 닫기 명령의 나이 (step) | 그때 관측된 손가락 벌림 (1 = 다 열림) | episode | 새 묶음이 다시 엶 | 성공: 다시 연 경우 | 성공: 닫힌 채 간 경우 |\n|---|---|---|---|---|---|---|")
for task in ("T3", "T10"):
    rows = []
    for tag in [t for t in TAGS[1:] if nsteps(t) == 50]:
        for sd, a, tr, ok in episodes(tag, task):
            c = a[:, LEFT] <= 0.5
            if len(a) < 60 or not c[49]:
                continue
            k = 49
            while k > 0 and c[k - 1]:
                k -= 1
            rows.append((50 - k, tr[50]["open_left"], bool(c[50]), ok))
    r = np.array(rows, float)
    for lo, hi in ((1, 2), (2, 4), (4, 6), (6, 9), (9, 99)):
        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if m.sum():
            ro = m & (r[:, 2] == 0); kp = m & (r[:, 2] == 1)
            print(f"| {task} | {lo}~{hi - 1} | {np.median(r[m, 1]):.2f} | {int(m.sum())} | {int(ro.sum())} | {int(r[ro, 3].sum())}/{int(ro.sum())} | {int(r[kp, 3].sum())}/{int(kp.sum())} |")
    ro = r[:, 2] == 0
    print(f"| {task} | 전체 | - | {len(r)} | {int(ro.sum())} | {int(r[ro, 3].sum())}/{int(ro.sum())} | {int(r[~ro, 3].sum())}/{int((~ro).sum())} |")
