"""T3 / T10 failures of the final candidate F10 (records only, no simulator): grasp error at the close, transport losses, and the
demonstrations' own values for the same quantities. Coordinator's request of 2026-12-12 04:25 (plan 52-13).
  conda activate lerobot-arena && python t3_t10_f10.py > ../logs/t3_t10_f10.tables.md
Definitions are the ones of diagnose_grasp.analyse (hand minus object at the close, against the demonstrated grasp point) and of
d1_carry.episode (lift = object 3 cm above its start; lost = object leaves the hand by more than 4 cm).
"""
import collections, json, sys
from pathlib import Path
import numpy as np
S = Path(__file__).parent
sys.path.insert(0, str(S))
import diagnose_grasp as dg
import layout_randomization as lr
fa = dg.fa
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"; FPS = 15
src = (S / "d1_carry.py").read_text()
exec(src[src.index("def demo_ref"):src.index("ALL = {}")])          # demo_ref(), episode() exactly as used for the earlier carry tables
med = lambda v, f="{:.1f}": "-" if len(v) == 0 else f.format(float(np.median(v)))
q = lambda v, f="{:.1f}": "-" if len(v) == 0 else f"{f.format(float(np.median(v)))} [{f.format(float(np.percentile(v, 10)))}~{f.format(float(np.percentile(v, 90)))}]"
import os
_T = os.environ.get("T3T10_TAGS", "").split() or ["eval_baseline_r1", "eval_f3_r1", "eval_f5_r1", "eval_f6_r1", "eval_f10_r1"]   # T3T10_TAGS="eval_f10_r1 eval_f12_r1" picks the runs
TAGS = [t for t in _T if (RUNS / t / "T3/summary.json").exists()]
FOCUS = os.environ.get("T3T10_FOCUS", "eval_f10_r1")          # the run whose episodes sections 2, 3, 5 and 6 look at
TARGETS = [("T3", "ketchup", "first", lambda r: np.array(r["basket"][:2])), ("T10", "alphabet_soup", "first", lambda r: np.array(r["basket"][:2])),
           ("T10", "tomato_sauce", "nearest", lambda r: np.array(r["basket"][:2]))]
meta3 = json.loads((dg.REPO / "environments/T03.json").read_text())
fold = lambda y: (y + 90.0) % 180.0 - 90.0
yaw3 = lambda s: fold(lr.sample(meta3["randomization"], np.random.default_rng(s), meta=meta3)["ketchup"]["yaw_deg"])

A = {}      # (tag, task, obj) -> analyse rows of the evaluation ; ("demo", task, obj) -> demo rows
C = {}      # (tag, task, obj) -> {seed: d1_carry episode dict}
for task, obj, which, goal in TARGETS:
    for tag in TAGS:
        if not (RUNS / tag / task / "summary.json").exists(): continue
        o = dg.analyse(task, task, obj, which, RUNS / tag, DATA / task)
        A[(tag, task, obj)] = [r for r in o["rows"] if r["src"] != "demo"]
        A[("demo", task, obj)] = [r for r in o["rows"] if r["src"] == "demo"]; A[("ref", task, obj)] = o
        ref = demo_ref(DATA / task, task, obj)
        C[(tag, task, obj)] = {d["seed"]: d for d in (episode(f, task, obj, goal, 0.10, ref) for f in sorted((RUNS / tag / task).glob("episode_seed*.npz"))) if d}

print("# T3 · T10: F10 의 실패를 기록으로 뜯어본 표 (t3_t10_f10.py)\n")
print("오차 = 닫는 명령이 나온 step 의 (손 − 물체) − 시범의 같은 값 평균. x 앞(+)뒤, y 왼(+)오른, z 위(+)아래. 단위 cm. 값은 중앙값 [10%~90%].\n")
print("## 1. 닫는 순간: 모델별 요약\n")
print("| 물체 | 모델 | 닫기까지 간 회차 | 이 파지로 들림 | 수평 오차 | 2.5cm 안 | x 오차 | y 오차 | z 오차 | 닫는 step | 도착 뒤 대기 step | 닫기 전 물체 1cm 넘게 밀림 | 명령 − 실제 손 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for task, obj, which, goal in TARGETS:
    for tag in ["demo"] + TAGS:
        R = A.get((tag, task, obj))
        if not R: continue
        e = 100 * np.array([r["err"] for r in R])
        print(f"| {task} {obj} | {'시범 (50개)' if tag == 'demo' else tag} | {len(R)} | {sum(r.get('grp') == 'lifted' for r in R) if tag != 'demo' else '-'} | {q([100 * r['err_xy'] for r in R])} | "
              f"{sum(r['err_xy'] < 0.025 for r in R)} | {q(e[:, 0], '{:+.1f}')} | {q(e[:, 1], '{:+.1f}')} | {q(e[:, 2], '{:+.1f}')} | {q([r['close'] for r in R], '{:.0f}')} | "
              f"{q([r['dwell'] for r in R], '{:.0f}')} | {sum(r['obj_moved_before'] > 0.01 for r in R)} | {q([100 * r['cmd_minus_act'] for r in R])} |")

print("\n## 2. F10: 닫는 순간의 수평 오차 구간별 결과\n")
print("| 물체 | 수평 오차 | 회차 | 이 파지로 들림 | episode 성공 |\n|---|---|---|---|---|")
for task, obj, which, goal in TARGETS:
    R = A[(FOCUS, task, obj)]
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 4), (4, 99)):
        B = [r for r in R if lo <= 100 * r["err_xy"] < hi]
        if B: print(f"| {task} {obj} | {lo}~{hi if hi < 99 else ''}cm | {len(B)} | {sum(r['grp'] == 'lifted' for r in B)} | {sum(r['src'] == 'ok' for r in B)} |")

print("\n## 3. F10 T3: 병의 위치·각도와 결과\n")
R = A[(FOCUS, "T3", "ketchup")]
print("| 병 각도 (180도 주기) | 회차 | 들림 | 성공 | y 오차 중앙값 | 수평 오차 중앙값 |\n|---|---|---|---|---|---|")
for lo in range(-90, 90, 30):
    B = [r for r in R if lo <= yaw3(r["seed"]) < lo + 30]
    if B: print(f"| {lo:+d}~{lo + 30:+d} | {len(B)} | {sum(r['grp'] == 'lifted' for r in B)} | {sum(r['src'] == 'ok' for r in B)} | {med([100 * r['err'][1] for r in B], '{:+.1f}')} | {med([100 * r['err_xy'] for r in B])} |")
ys = np.array([r["obj0_xy"][1] for r in R]); xs = np.array([r["obj0_xy"][0] for r in R])
print("\n| 병 초기 y (왼쪽이 +) 3등분 | 범위 (cm) | 회차 | 들림 | 성공 | y 오차 중앙값 |\n|---|---|---|---|---|---|")
for k, (lo, hi) in enumerate(zip(np.percentile(ys, [0, 33.3, 66.7]), np.percentile(ys, [33.3, 66.7, 100]))):
    B = [r for r in R if lo <= r["obj0_xy"][1] <= hi + 1e-9] if k == 2 else [r for r in R if lo <= r["obj0_xy"][1] < hi]
    print(f"| {k + 1} | {100 * lo:.1f}~{100 * hi:.1f} | {len(B)} | {sum(r['grp'] == 'lifted' for r in B)} | {sum(r['src'] == 'ok' for r in B)} | {med([100 * r['err'][1] for r in B], '{:+.1f}')} |")
print("\n| 병 초기 x (앞이 +) 3등분 | 범위 (cm) | 회차 | 들림 | 성공 | x 오차 중앙값 |\n|---|---|---|---|---|---|")
for k, (lo, hi) in enumerate(zip(np.percentile(xs, [0, 33.3, 66.7]), np.percentile(xs, [33.3, 66.7, 100]))):
    B = [r for r in R if lo <= r["obj0_xy"][0] <= hi + 1e-9] if k == 2 else [r for r in R if lo <= r["obj0_xy"][0] < hi]
    print(f"| {k + 1} | {100 * lo:.1f}~{100 * hi:.1f} | {len(B)} | {sum(r['grp'] == 'lifted' for r in B)} | {sum(r['src'] == 'ok' for r in B)} | {med([100 * r['err'][0] for r in B], '{:+.1f}')} |")
for ax, nm in ((0, "x"), (1, "y")):
    un = [r for r in R if r["obj_moved_before"] < 0.01]
    a = np.polyfit([r["obj0_xy"][ax] for r in un], [r["hand_xy"][ax] for r in un], 1)[0]
    print(f"\n손이 병의 초기 {nm} 를 따라가는 기울기(시범은 1): {a:+.2f} (밀리지 않은 {len(un)}회)")

print("\n## 4. 들어 올린 뒤 (F10 과 비교 모델): 운반\n")
print("| 물체 | 모델 | 들림 | 성공 | 운반 실패 | 그중 닫은 채 미끄러짐 / 목표 전에 놓음 / 끝까지 쥠 | 미끄러짐: 들린 뒤 step | 운반 실패의 파지 수평 오차 / 성공의 | 운반 실패의 파지 z 오차 / 성공의 | 들린 뒤 10 step 손 안 이동 (cm): 운반 실패 / 성공 |\n|---|---|---|---|---|---|---|---|---|---|")
for task, obj, which, goal in TARGETS:
    for tag in TAGS:
        D = C.get((tag, task, obj))
        if not D: continue
        L = [d for d in D.values() if d.get("lifted")]; TR = [d for d in L if d["stage"] == "transport"]; OK = [d for d in L if d["ok"]]
        slip = [d for d in TR if d.get("t_lost") and not d["cmd_open_before_lost"]]; rel = [d for d in TR if d.get("t_lost") and d["cmd_open_before_lost"]]; held = [d for d in TR if not d.get("t_lost")]
        print(f"| {task} {obj} | {tag} | {len(L)} | {sum(d['ok'] for d in D.values())} | {len(TR)} | {len(slip)} / {len(rel)} / {len(held)} | {q([d['lost_after_lift'] for d in slip], '{:.0f}')} | "
              f"{med([d['grasp_err_xy'] for d in TR])} / {med([d['grasp_err_xy'] for d in OK])} | {med([d['grasp_err_z'] for d in TR], '{:+.1f}')} / {med([d['grasp_err_z'] for d in OK], '{:+.1f}')} | "
              f"{med([d['creep_10'] for d in TR])} / {med([d['creep_10'] for d in OK])} |")

print("\n## 5. F10 의 실패 episode 목록\n")
for task in ("T3", "T10"):
    objs = [o for t, o, w, g in TARGETS if t == task]
    print(f"### {task}\n")
    print("| seed | 실패 단계 | 물체 | 닫는 step | 오차 x, y, z (cm) | 수평 | 닫기 전 밀림 (cm) | 이 파지로 들린 높이 (cm) | 닫기 → 들림 → 빠짐 | 빠질 때 | 손 속도 (m/s) · 위로 | 목표까지: 처음 → 빠질 때 (cm) | TA 분류 사유 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    seeds = sorted({r["seed"] for o in objs for r in A[(FOCUS, task, o)] if r["src"] != "ok"} | {s for o in objs for s, d in C[(FOCUS, task, o)].items() if not d["ok"]})
    for s in seeds:
        for o in objs:
            r = next((r for r in A[(FOCUS, task, o)] if r["seed"] == s), None); d = C[(FOCUS, task, o)].get(s)
            if d is None: continue
            extra = f" (병 각도 {yaw3(s):+.0f})" if task == "T3" else ""
            g = f"{100 * r['err'][0]:+.1f}, {100 * r['err'][1]:+.1f}, {100 * r['err'][2]:+.1f} | {100 * r['err_xy']:.1f} | {100 * r['obj_moved_before']:.1f} | {100 * r['lift']:.1f}" if r else "- | - | - | -"
            if d.get("lifted"):
                t = f"{d['t_close']} → {d['t_lift']} → {d['t_lost'] if d.get('t_lost') else '안 빠짐'}"
                w = ("열림(놓음)" if d["cmd_open_before_lost"] else "닫힘(미끄러짐)") if d.get("t_lost") else "-"
                v = f"{d['hand_speed']:.2f} · {d['hand_vz']:+.2f}" if d.get("t_lost") else "-"
                gd = f"{d['goal_dist_start']:.0f} → {d['goal_dist_at_lost']:.0f}" if d.get("t_lost") else f"끝 {d['end_goal_dist']:.0f}"
            else:
                t, w, v, gd = f"안 들림 (최대 {100 * d['lift_max']:.1f}cm)", "-", "-", "-"
            print(f"| {s - 100000}{extra} | {d['stage']} | {o} | {r['close'] if r else '-'} | {g} | {t} | {w} | {v} | {gd} | {d['why'][:60]} |")
    print()

print("## 6. 시범(오라클)의 같은 값\n")
print("| 물체 | 시범 수 | 잡는 점의 퍼짐 (표준편차 x, y, z cm) | 도착 뒤 닫기까지 대기 step | 닫기 → 손이 5mm 오를 때까지 step | 잡은 뒤 손가락 벌림 (0 닫힘 ~ 1 열림) | 닫기 5/10/15/20/30 step 전 손 높이 (닫는 높이보다 cm) |\n|---|---|---|---|---|---|---|")
for task, obj, which, goal in TARGETS:
    R = A[("demo", task, obj)]; o = A[("ref", task, obj)]
    print(f"| {task} {obj} | {len(R)} | {100 * o['ref_sd'][0]:.2f}, {100 * o['ref_sd'][1]:.2f}, {100 * o['ref_sd'][2]:.2f} | {q([r['dwell'] for r in R], '{:.0f}')} | "
          f"{q([r['close_to_lift'] for r in R if r['close_to_lift'] is not None], '{:.0f}')} | {q([r['opening_hold'] for r in R], '{:.2f}')} | {' / '.join(f'{100 * v:+.1f}' for v in o['descent'])} |")
print("\n| 물체 | 모델 | 닫기 → 손이 5mm 오를 때까지 step | 잡은 뒤 손가락 벌림 | 닫기 직전 5 step 접근 속도 (mm/step) |\n|---|---|---|---|---|")
for task, obj, which, goal in TARGETS:
    for tag in ["demo", FOCUS]:
        R = A[(tag, task, obj)]
        for nm, B in (("성공", [r for r in R if r["src"] == "ok"]), ("파지 실패", [r for r in R if r["src"] == "fail" and r.get("grp") == "missed"]), ("전부", R)) if tag != "demo" else (("시범", R),):
            if B: print(f"| {task} {obj} | {tag if tag != 'demo' else '시범'} · {nm} ({len(B)}) | {q([r['close_to_lift'] for r in B if r['close_to_lift'] is not None], '{:.0f}')} | {q([r['opening_hold'] for r in B], '{:.2f}')} | {q([1000 * r['speed'] for r in B], '{:.1f}')} |")
