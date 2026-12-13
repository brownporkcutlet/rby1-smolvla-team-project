"""D1 part A (records only): transport failures of the pick-and-place tasks. For every evaluation episode in which the object was
lifted >= 3 cm: which hand carried it, when it left the hand, whether the gripper command was closed (slip) or open (release) at
that moment, how the hand was moving, how far the grasp was off at the close, where the object ended.
  python d1_carry.py > ../logs/d1/carry.md      (writes ../logs/d1/carry.json too)
"""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
fa = dg.fa
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"; EXP = Path.home() / "datasets/vla_lab_exp"; FPS = 15
TAGS = {"baseline": ["eval_baseline_r1", "eval_baseline_r2", "eval_baseline_r3"], "결합": ["eval_combo_r1", "eval_combo_r2", "eval_combo_r3"]}
# task, object, goal xy function, goal radius (failure_analysis.py), demonstrations folder per model
T = [("T1", "bowl", lambda r: np.array(r["plate"][:2]), 0.065), ("T2", "bowl", lambda r: np.array(r["plate"][:2]), 0.08),
     ("T3", "ketchup", lambda r: np.array(r["basket"][:2]), 0.10), ("T8", "middle_bowl", lambda r: np.array(r["back_bowl"][:2]), 0.14),
     ("T10", "alphabet_soup", lambda r: np.array(r["basket"][:2]), 0.10), ("T10", "tomato_sauce", lambda r: np.array(r["basket"][:2]), 0.10),
     ("T7", "bowl", lambda r: np.array([0.53, 0.18]), 0.08), ("T9", "bowl", lambda r: np.array([0.50, 0.0]), 0.12)]
med = lambda v, f="{:.1f}": "-" if len(v) == 0 else f.format(float(np.median(v)))


def demo_ref(folder, task, obj):
    """hand-minus-object at the close that lifts the object, averaged over the demonstrations; and the demonstrations' own carry"""
    out = []
    for e in dg.load_demos(folder, task, obj, "nearest"):
        if e["close"]:
            i, h, j = e["close"]; out.append(e["tcp"][h][i] - e["obj"][i])
    return np.mean(out, axis=0) if out else np.zeros(3)


def episode(f, task, obj, goal, rad, ref):
    z = np.load(f); tr = [json.loads(x) for x in z["trace"]]
    if not tr or obj not in tr[0]:
        return None
    a = z["actions"]; n = len(tr); ok = bool(z["success"])
    marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
    stage, why = ("", "") if ok else fa.classify(task, tr, marks)
    p = np.array([r[obj] for r in tr]); tcp = {"left": np.array([r["tcp_left"] for r in tr]), "right": np.array([r["tcp_right"] for r in tr])}
    opn = {"right": a[:n, 14] > 0.5, "left": a[:n, 15] > 0.5}
    d = dict(seed=int(f.stem.replace("episode_seed", "")), ok=ok, stage=stage, why=why, n=n, lift_max=float(p[:, 2].max() - p[0, 2]))
    up = np.where(p[:, 2] >= p[0, 2] + 0.03)[0]
    if len(up) == 0:
        return d
    tl = int(up[0]); h = min(("left", "right"), key=lambda s: np.linalg.norm(tcp[s][tl] - p[tl])); hd = tcp[h]
    d.update(lifted=True, t_lift=tl, hand=h, hand_dist_at_lift=float(np.linalg.norm(hd[tl] - p[tl])))
    # the close command that precedes the lift
    c = tl
    while c > 0 and not opn[h][c]: c -= 1
    tc = c + 1 if opn[h][c] else 0
    d["t_close"] = tc; d["closed_at_lift"] = bool(not opn[h][tl])
    e = (hd[tc] - p[tc]) - ref
    d["grasp_err_xy"] = 100 * float(np.linalg.norm(e[:2])); d["grasp_err_z"] = 100 * float(e[2]); d["grasp_err"] = (100 * e).tolist()
    d["pushed_before_close"] = 100 * float(np.linalg.norm(p[tc, :2] - p[0, :2]))
    # when does the object stop moving with the hand?
    off = p - hd; base = off[tl:tl + 3].mean(axis=0)
    dev = np.linalg.norm(off - base, axis=1)
    lost = [t for t in range(tl + 1, n) if dev[t] > 0.04]
    if lost:
        t = lost[0]; d["t_lost"] = t; d["lost_after_lift"] = t - tl; d["cmd_open_at_lost"] = bool(opn[h][t])
        # was the gripper commanded open shortly before (release) or still closed (slip)?
        d["cmd_open_before_lost"] = bool(opn[h][max(t - 8, 0):t + 1].any())
        v = np.diff(hd[max(t - 6, 0):t + 1], axis=0) * FPS
        d["hand_speed"] = float(np.linalg.norm(v, axis=1).mean()) if len(v) else 0.0
        d["hand_vz"] = float(v[:, 2].mean()) if len(v) else 0.0
        d["hand_acc"] = float(np.linalg.norm(np.diff(v, axis=0), axis=1).max() * FPS) if len(v) > 1 else 0.0
        d["hand_rise"] = 100 * float(hd[t, 2] - hd[tc, 2]); d["obj_rise"] = 100 * float(p[t, 2] - p[0, 2])
        g = goal(tr[t]); d["goal_dist_at_lost"] = 100 * float(np.linalg.norm(p[t, :2] - g)); d["goal_dist_start"] = 100 * float(np.linalg.norm(p[0, :2] - goal(tr[0])))
        d["carried_frac"] = float(1 - d["goal_dist_at_lost"] / max(d["goal_dist_start"], 1e-6))
        d["slip_drift"] = 100 * float(np.linalg.norm(off[max(t - 1, tl)] - base))        # slow creep in the hand before the loss
    else:
        d["t_lost"] = None
    d["creep_10"] = 100 * float(dev[min(tl + 10, n - 1)]); d["creep_30"] = 100 * float(dev[min(tl + 30, n - 1)])
    g = goal(tr[-1]); d["end_goal_dist"] = 100 * float(np.linalg.norm(p[-1, :2] - g)); d["end_z"] = float(p[-1, 2]); d["fell"] = bool(p[-1, 2] < fa.TABLE_Z - 0.05)
    # other things that moved (collision proxy): any other tracked object that shifted > 2 cm between the lift and the loss / end
    te = d["t_lost"] or n - 1
    moved = {k: 100 * float(np.linalg.norm(np.array(tr[te][k][:2]) - np.array(tr[tl][k][:2]))) for k in tr[0] if k not in (obj, "tcp_left", "tcp_right", "open_left", "open_right") and isinstance(tr[0][k], list)}
    d["others_moved"] = {k: round(v, 1) for k, v in moved.items() if v > 2.0}
    # number of lifts (regrasps)
    d["n_closes"] = int(sum(1 for i in range(1, n) if opn[h][i - 1] and not opn[h][i]))
    return d


ALL = {}
for task, obj, goal, rad in T:
    ref = demo_ref(DATA / task, task, obj)
    for model, tags in TAGS.items():
        rows = []
        for tag in tags:
            if not (RUNS / tag / task / "summary.json").exists(): continue
            for f in sorted((RUNS / tag / task).glob("episode_seed*.npz")):
                d = episode(f, task, obj, goal, rad, ref)
                if d: d["tag"] = tag; rows.append(d)
        ALL[f"{task}|{obj}|{model}"] = rows
(RUNS / "logs/d1/carry.json").write_text(json.dumps(ALL, default=float))

print("## A. 운반: 물체가 3cm 이상 들린 episode 에서 무슨 일이 있었나\n")
print("용어: 빠짐 = 물체가 손과 같이 움직이다가 손에서 4cm 넘게 벗어난 순간. 그때 그리퍼 명령이 닫힘이면 '미끄러짐', 직전 8 step 안에 열림 명령이 있었으면 '놓음'.\n")
print("| task · 물체 | 모델 | 회차 수 | episode | 들림 | 성공 | 운반 실패 (TA 분류) | 운반 실패 중: 닫은 채 미끄러짐 / 목표 전에 놓음 / 끝까지 쥐고 있음 | 미끄러짐: 들린 뒤 step 중앙값 [최소~최대] | 미끄러질 때 손 속도 (m/s) · 상승 중인 비율 | 닫는 순간 파지 수평 오차 중앙값: 운반 실패 / 성공 (cm) | 파지 높이 오차 중앙값: 운반 실패 / 성공 (cm) | 운반 실패 중 파지 오차 2.5cm 초과 | 테이블 밖으로 떨어짐 | 다른 물체가 2cm 넘게 움직임 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for key, rows in ALL.items():
    task, obj, model = key.split("|")
    if not rows: continue
    L = [r for r in rows if r.get("lifted")]; TR = [r for r in rows if r["stage"] == "transport" and r.get("lifted")]; OK = [r for r in L if r["ok"]]
    slip = [r for r in TR if r.get("t_lost") and not r["cmd_open_before_lost"]]; rel = [r for r in TR if r.get("t_lost") and r["cmd_open_before_lost"]]; held = [r for r in TR if not r.get("t_lost")]
    la = [r["lost_after_lift"] for r in slip]
    print(f"| {task} {obj} | {model} | {len({r['tag'] for r in rows})} | {len(rows)} | {len(L)} | {sum(r['ok'] for r in rows)} | {len(TR)} | {len(slip)} / {len(rel)} / {len(held)} | "
          f"{med(la, '{:.0f}')} [{min(la) if la else '-'}~{max(la) if la else '-'}] | {med([r['hand_speed'] for r in slip], '{:.2f}')} · {sum(r['hand_vz'] > 0.02 for r in slip)}/{len(slip)} | "
          f"{med([r['grasp_err_xy'] for r in TR])} / {med([r['grasp_err_xy'] for r in OK])} | {med([r['grasp_err_z'] for r in TR], '{:+.1f}')} / {med([r['grasp_err_z'] for r in OK], '{:+.1f}')} | "
          f"{sum(r['grasp_err_xy'] > 2.5 for r in TR)}/{len(TR)} | {sum(r['fell'] for r in TR)} | {sum(bool(r['others_moved']) for r in TR)} |")
print("\n## A2. 파지 오차와 그 뒤의 운명 (들린 episode 전체, 두 모델·모든 회차 합침)\n")
print("| task · 물체 | 파지 수평 오차 구간 | 들린 episode | 성공 | 운반 실패 | 그 밖의 실패 |\n|---|---|---|---|---|---|")
for task, obj, goal, rad in T:
    L = [r for k, rows in ALL.items() if k.startswith(f"{task}|{obj}|") for r in rows if r.get("lifted")]
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 4), (4, 99)):
        B = [r for r in L if lo <= r["grasp_err_xy"] < hi]
        if B: print(f"| {task} {obj} | {lo}~{hi if hi < 99 else ''}cm | {len(B)} | {sum(r['ok'] for r in B)} ({100*sum(r['ok'] for r in B)/len(B):.0f}%) | {sum(r['stage'] == 'transport' for r in B)} | {sum((not r['ok']) and r['stage'] != 'transport' for r in B)} |")
print("\n## A3. 운반 실패 episode 목록 (결합 모델)\n")
print("| task · 물체 | 회차 | seed | 손 | 닫기 → 들림 → 빠짐 (step) | 빠질 때 그리퍼 명령 | 손 속도 (m/s), 상하 속도 | 손이 닫은 높이보다 (cm) | 파지 오차 x, y, z (cm) | 닫기 전 물체 밀림 (cm) | 목표까지 (cm): 시작 → 빠질 때 → 끝 | 닫기 횟수 | 다른 물체 이동 | TA 분류 설명 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for key, rows in ALL.items():
    task, obj, model = key.split("|")
    if model != "결합": continue
    for r in rows:
        if r["stage"] == "transport" and r.get("lifted"):
            ge = r["grasp_err"]
            if r.get("t_lost"):
                print(f"| {task} {obj} | {r['tag'][-2:]} | {r['seed'] - 100000} | {r['hand']} | {r['t_close']} → {r['t_lift']} → {r['t_lost']} | {'열림(놓음)' if r['cmd_open_before_lost'] else '닫힘(미끄러짐)'} | {r['hand_speed']:.2f}, {r['hand_vz']:+.2f} | {r['hand_rise']:+.1f} | {ge[0]:+.1f}, {ge[1]:+.1f}, {ge[2]:+.1f} | {r['pushed_before_close']:.1f} | "
                      f"{r['goal_dist_start']:.0f} → {r['goal_dist_at_lost']:.0f} → {r['end_goal_dist']:.0f} | {r['n_closes']} | {r['others_moved'] or ''} | {r['why'][:70]} |")
            else:
                print(f"| {task} {obj} | {r['tag'][-2:]} | {r['seed'] - 100000} | {r['hand']} | {r['t_close']} → {r['t_lift']} → (안 빠짐) | - | - | - | {ge[0]:+.1f}, {ge[1]:+.1f}, {ge[2]:+.1f} | {r['pushed_before_close']:.1f} | → 끝 {r['end_goal_dist']:.0f} | {r['n_closes']} | {r['others_moved'] or ''} | {r['why'][:70]} |")
