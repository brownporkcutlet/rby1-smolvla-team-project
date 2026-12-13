"""Every re-plan (chunk start) that falls while the left hand holds a closed command: does the new chunk start with 'open'?"""
import json, re, sys
from pathlib import Path
import numpy as np
RUNS = Path.home() / "vla_lab_runs"
OBJ = {"T3": "ketchup", "T10": "alphabet_soup"}
def nsteps(tag):
    m = re.search(r"n(\d+)_r\d+$", tag); return int(m.group(1)) if m else 50
rows = []
for task in ("T3", "T10"):
    for tag in ("eval_f3_r1", "eval_f5_r1", "eval_f6_r1", "eval_f10_r1", "eval_f10n40_r1"):
        N = nsteps(tag)
        for f in sorted((RUNS / tag / task).glob("episode_seed*.npz")):
            z = np.load(f); a = z["actions"]; tr = [json.loads(x) for x in z["trace"]]; ok = bool(z["success"]); sd = int(f.stem[-3:])
            c = a[:, 15] <= 0.5
            z0 = tr[0][OBJ[task]][2]
            for b in range(N, min(len(a), 400), N):
                if not c[b - 1]: continue           # the previous chunk ended with 'closed'
                k = b - 1
                while k > 0 and c[k - 1]: k -= 1     # start of this closed run
                t = tr[b]; o = np.array(t[OBJ[task]]); h = np.array(t["tcp_left"]); bk = np.array(t["basket"])
                rows.append(dict(task=task, tag=tag, N=N, sd=sd, ok=ok, b=b, age=b - k, reopen=not c[b], opening=t["open_left"], lift=o[2] - z0,
                                 hand_obj=float(np.linalg.norm(h[:2] - o[:2])), obj_goal=float(np.linalg.norm(o[:2] - bk[:2])), hand_goal=float(np.linalg.norm(h[:2] - bk[:2]))))
import collections
def show(title, key, R):
    print(f"\n### {title}\n| 과제 | 구간 | 재계획 수 | 다시 엶 | 비율 | 그 episode 성공 (다시 엶 / 안 엶) |\n|---|---|---|---|---|---|")
    G = collections.defaultdict(list)
    for r in R: G[(r["task"], key(r))].append(r)
    for (task, k), g in sorted(G.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        ro = [r for r in g if r["reopen"]]; no = [r for r in g if not r["reopen"]]
        print(f"| {task} | {k} | {len(g)} | {len(ro)} | {100 * len(ro) / len(g):.0f}% | {sum(r['ok'] for r in ro)}/{len(ro)} · {sum(r['ok'] for r in no)}/{len(no)} |")
H = [r for r in rows if r["lift"] > 0.01 or r["age"] <= 60]      # holding (object lifted) or shortly after the close command
show("n=50 과 n=40 (F10 가중치만): 닫힌 채 맞은 재계획", lambda r: f"{r['tag']} b={r['b']}", [r for r in rows if r["tag"] in ("eval_f10_r1", "eval_f10n40_r1") and r["b"] <= 160])
def phase(r):
    if r["lift"] < 0.005: return "1 아직 안 들림 (닫기 나이 " + ("≤5" if r["age"] <= 5 else "6~20" if r["age"] <= 20 else ">20") + ")"
    if r["obj_goal"] > 0.12: return "2 들고 옮기는 중 (목표 12cm 밖)"
    return "3 목표 위 (12cm 안)"
show("단계별 (모델 5개 합침, 400 step 전)", phase, rows)
show("들고 옮기는 중: 손가락 벌림 관측값별", lambda r: "벌림 " + ("<0.30" if r["opening"] < 0.30 else "0.30~0.40" if r["opening"] < 0.40 else "0.40~0.50" if r["opening"] < 0.5 else "0.50~0.60" if r["opening"] < 0.6 else "≥0.60"), [r for r in rows if phase(r)[0] == "2"])
show("들고 옮기는 중: 든 높이별", lambda r: "높이 " + ("<3cm" if r["lift"] < 0.03 else "3~10cm" if r["lift"] < 0.10 else "10~25cm" if r["lift"] < 0.25 else "≥25cm"), [r for r in rows if phase(r)[0] == "2"])
show("들고 옮기는 중: 손-물체 수평 거리별", lambda r: "거리 " + ("<1.5cm" if r["hand_obj"] < 0.015 else "1.5~2.5cm" if r["hand_obj"] < 0.025 else "≥2.5cm"), [r for r in rows if phase(r)[0] == "2"])
show("들고 옮기는 중: 모델별", lambda r: r["tag"], [r for r in rows if phase(r)[0] == "2"])
print()
for tag, b in (("eval_f10n40_r1", 80), ("eval_f10n40_r1", 120), ("eval_f10_r1", 100), ("eval_f10_r1", 50)):
    g = [r for r in rows if r["task"] == "T10" and r["tag"] == tag and r["b"] == b]
    for nm, s in (("reopen", [r for r in g if r["reopen"]]), ("kept  ", [r for r in g if not r["reopen"]])):
        print(tag, b, nm, len(s), "lift cm:", " ".join(f"{100*r['lift']:.0f}" for r in sorted(s, key=lambda r: r['lift'])), "| age:", " ".join(str(r['age']) for r in sorted(s, key=lambda r: r['lift']))[:150])
        print("      opening:", " ".join(f"{r['opening']:.2f}" for r in sorted(s, key=lambda r: r['lift']))[:200], "| hand-obj cm:", " ".join(f"{100*r['hand_obj']:.1f}" for r in sorted(s, key=lambda r: r['lift']))[:200])
