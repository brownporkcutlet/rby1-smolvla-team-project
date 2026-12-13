"""T9 drawer-closing push, from records only: how deep the pushing (left) hand goes, commanded vs reached, per model.

  python t9_push.py > ../logs/t9_push.md
Per evaluation episode in which the drawer was opened (>= 10 cm) and closing began: the left TCP at its deepest point (largest x in the
robot frame) after the drawer's largest opening, the commanded TCP there (forward kinematics of the policy's joint targets), the
drawer's final opening. Groups: success / under-push (place failure with the drawer left >= 1.15 mm open) per model, and the
demonstrations (T9_extra50, the same oracle as the 50 base demonstrations).
"""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
fa = dg.fa
RUNS = Path.home() / "vla_lab_runs"; EXP = Path.home() / "datasets/vla_lab_exp"
NAMES = json.loads((EXP / "merged/RBY1-T1-T10-T4pull20-T7grasp55/meta/info.json").read_text())["features"]["action"]["names"]
TAGS = [t for t in ["eval_combo_r1", "eval_combo_r2", "eval_combo_r3", "eval_f2vlm_r1", "eval_f3_r1", "eval_f4_r1", "eval_f5_r1", "eval_f8_r1", "eval_f10_r1", "eval_f11_r1", "eval_f6_r1"] if (RUNS / t / "T9" / "summary.json").exists()]
THR = 0.00115


def episode(f):
    z = np.load(f); tr = [json.loads(x) for x in z["trace"]]
    keys = [k for k in tr[0] if "Drawer" in k]
    Q = np.array([[t[k] for k in keys] for t in tr]); q = Q[:, int(Q.max(0).argmax())]
    if q.max() < 0.10:
        return None
    ok = bool(z["success"]); kind = "success"
    if not ok:
        marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
        st = fa.classify("T9", tr, marks)[0]
        if st != "place":
            return None
        kind = "under-push" if q[-1] >= THR else "place-other"
    i0 = int(q.argmax()); tl = np.array([t["tcp_left"] for t in tr])
    # the push: the deepest left-hand point while the drawer is closing (opening below 5 cm), else after the largest opening
    idx = np.nonzero((np.arange(len(q)) > i0) & (q < 0.05))[0]
    if len(idx) == 0:
        return None
    win = idx[idx < idx[0] + 90]          # 6 s from the moment the drawer is nearly closed
    k = int(win[np.argmax(tl[win, 0])])
    A = z["actions"]; cmd = dg.fk(NAMES, A[min(k, len(A) - 1)], "left")
    cmdmax = max(dg.fk(NAMES, A[min(j, len(A) - 1)], "left")[0] for j in range(max(k - 15, 0), min(k + 5, len(A))))
    return dict(kind=kind, k=k, x=tl[k, 0], y=tl[k, 1], zz=tl[k, 2], cx=cmd[0], cxmax=cmdmax, final=q[-1], qk=q[k], steps=len(tr))


def demos(folder):
    out = []
    for ep in sorted((folder / "oracle_raw_meta").glob("episode-*")):
        meta = json.loads((ep / "episode.json").read_text()); names = meta["joint_names"]
        z = np.load(ep / "trajectory.npz"); ee = z["observation.ee_pose"][:, 0:3].astype(float); act = z["action"]
        n = len(ee); lo = n // 2
        k = lo + int(np.argmax(ee[lo:, 0]))            # deepest left-hand point in the second half = the push
        cx = max(dg.fk(names, act[j], "left")[0] for j in range(max(k - 15, 0), min(k + 5, n)))
        hold = int(((ee[lo:, 0] > ee[k, 0] - 0.002)).sum())
        out.append(dict(x=ee[k, 0], y=ee[k, 1], zz=ee[k, 2], cxmax=cx, k=k, hold=hold, steps=n))
    return out


def stat(v, s=100, f="{:.2f}"):
    v = np.asarray(v, float) * s
    return "-" if len(v) == 0 else f"{f.format(np.median(v))} [{f.format(v.min())}~{f.format(v.max())}]"


D = demos(EXP / "T9_extra50")
print("# T9 서랍 닫기: 미는 손(왼손)이 얼마나 깊이 가는가 (기록만, 새 평가 없음)\n")
print("x = 로봇 기준 앞쪽(서랍을 미는 방향). '명령'은 정책이 낸 관절 목표를 순기구학으로 바꾼 손끝 위치(가장 깊은 지점 전후 1초의 최댓값). 값은 중앙값 [최소~최대].\n")
print("| 모델 | 구분 | 회 | 손 x 도달 (cm) | 손 x 명령 (cm) | 명령 − 도달 (cm) | 손 y (cm) | 손 z (cm) | 서랍 최종 열림 (mm) |\n|---|---|---|---|---|---|---|---|---|")
print(f"| 시범 (T9_extra50) | 성공 | {len(D)} | {stat([d['x'] for d in D])} | {stat([d['cxmax'] for d in D])} | {stat([d['cxmax'] - d['x'] for d in D])} | {stat([d['y'] for d in D])} | {stat([d['zz'] for d in D])} | 0.1 |")
allrows = {}
for tag in TAGS:
    rows = [r for r in (episode(f) for f in sorted((RUNS / tag / "T9").glob("episode_seed*.npz"))) if r]
    allrows[tag] = rows
    for kind in ("success", "under-push"):
        g = [r for r in rows if r["kind"] == kind]
        if g:
            print(f"| {tag} | {'성공' if kind == 'success' else '덜 닫힘'} | {len(g)} | {stat([r['x'] for r in g])} | {stat([r['cxmax'] for r in g])} | {stat([r['cxmax'] - r['x'] for r in g])} | {stat([r['y'] for r in g])} | {stat([r['zz'] for r in g])} | {stat([r['final'] for r in g], 1000, '{:.1f}')} |")
print("\n## 덜 닫힌 episode 를 두 형태로")
print("| 모델 | 덜 닫힘 | 옆으로 어긋남 (|y − 시범 중앙값| > 2.5cm) | 깊이만 모자람 | 깊이만 모자란 것의 서랍 최종 열림 (mm) | 손이 물러난 뒤 다시 밀기 |\n|---|---|---|---|---|---|")
ymed = float(np.median([d["y"] for d in D]))
for tag, rows in allrows.items():
    g = [r for r in rows if r["kind"] == "under-push"]
    lat = [r for r in g if abs(r["y"] - ymed) > 0.025]; dep = [r for r in g if abs(r["y"] - ymed) <= 0.025]
    print(f"| {tag} | {len(g)} | {len(lat)} | {len(dep)} | {stat([r['final'] for r in dep], 1000, '{:.1f}')} | 0 (끝까지 대기: {sum(r['steps'] >= 1040 for r in g)}/{len(g)}) |")
print(f"\n시범: 가장 깊은 지점에 머무는 길이(도달 x 가 최댓값에서 2mm 안) 중앙값 {int(np.median([d['hold'] for d in D]))} frame, 시범 길이 {int(np.median([d['steps'] for d in D]))} frame.")
