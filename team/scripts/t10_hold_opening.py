import json, re
from pathlib import Path
import numpy as np, collections
RUNS = Path.home() / "vla_lab_runs"
OBJ = {"T3": "ketchup", "T10": "alphabet_soup"}; NORM = {"T3": (0.38, 0.62), "T10": (0.60, 0.76)}
def nsteps(tag):
    m = re.search(r"n(\d+)_r\d+$", tag); return int(m.group(1)) if m else 50
G = collections.defaultdict(list)
for task in ("T3", "T10"):
    for tag in ("eval_baseline_r1", "eval_f3_r1", "eval_f5_r1", "eval_f6_r1", "eval_f10_r1", "eval_f10n40_r1"):
        N = nsteps(tag)
        for f in sorted((RUNS / tag / task).glob("episode_seed*.npz")):
            z = np.load(f); a = z["actions"]; tr = [json.loads(x) for x in z["trace"]]; ok = bool(z["success"]); sd = int(f.stem[-3:])
            c = a[:, 15] <= 0.5; t = np.flatnonzero(np.diff(c.astype(int)) != 0) + 1
            f0 = next((int(s) for s in t if c[s]), None)
            if f0 is None or f0 > 150: G[(task, tag, "닫기 없음")].append((sd, ok, False, None)); continue
            # settled opening of the FIRST grasp: 20..28 steps after the first run of >= 15 closed commands
            k = f0
            while k < len(a) - 30 and not c[k:k + 15].all(): k += 1
            op = float(np.median([tr[s]["open_left"] for s in range(k + 20, k + 29)]))
            lo, hi = NORM[task]
            cls = "빈손 (<0.15)" if op < 0.15 else "좁게 잡힘" if op < lo else "시범과 같은 폭" if op <= hi else "넓게 잡힘 (> %.2f)" % hi
            z0 = tr[0][OBJ[task]][2]
            bump = max(abs(tr[s][OBJ[task]][2] - z0) for s in range(0, k + 1))            # object height disturbed before the close command
            re_b = any((not c[s]) and s % N == 0 and f0 < s < 185 for s in t)
            G[(task, tag, cls)].append((sd, ok, re_b, op, bump))
print("| 과제 | 평가 | 첫 파지 뒤 손가락 벌림 | episode | 성공 | 묶음 첫 step 에 다시 엶 (185 전) | 닫기 전 물체 높이 흔들림 중앙값 (cm) | seed (실패) |\n|---|---|---|---|---|---|---|---|")
for (task, tag, cls), g in sorted(G.items()):
    b = [x[4] for x in g if len(x) > 4]
    print(f"| {task} | {tag} | {cls} | {len(g)} | {sum(x[1] for x in g)} | {sum(x[2] for x in g)} | {100*np.median(b) if b else float('nan'):.1f} | {' '.join(str(x[0]) for x in g if not x[1])[:90]} |")
