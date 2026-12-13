"""D1 part C (records only): the oracle demonstrations' own margins.
1) carry stability: how much the object shifts inside the hand between the lift and the release (demonstrations vs successful and failed evaluation carries)
2) end-state margins against the failure_analysis.py thresholds (final joint values, final object-to-goal distance)
3) the oracle's own failed seeds
  python d1_demo_margin.py > ../logs/d1/demo_margin.md
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"; EXP = Path.home() / "datasets/vla_lab_exp"
med = lambda v, f="{:.2f}": "-" if len(v) == 0 else f.format(float(np.median(v)))
rng = lambda v, f="{:.2f}": "-" if len(v) == 0 else f"{f.format(float(np.median(v)))} [{f.format(float(np.min(v)))}~{f.format(float(np.max(v)))}]"
CARRY = [("T1", "bowl"), ("T2", "bowl"), ("T8", "middle_bowl"), ("T9", "bowl"), ("T7", "bowl"), ("T3", "ketchup"), ("T10", "alphabet_soup"), ("T10", "tomato_sauce")]


def demo_carry(folder, task, obj):
    out = []
    for e in dg.load_demos(folder, task, obj, "nearest"):
        o = e["obj"]; up = np.where(o[:, 2] >= o[0, 2] + 0.03)[0]
        if len(up) == 0: continue
        tl = int(up[0]); h = min(("left", "right"), key=lambda s: np.linalg.norm(e["tcp"][s][tl] - o[tl])); hd = e["tcp"][h]
        # release = the hand's opening grows again after the lift
        op = e["opening"][h]; rel = [t for t in range(tl, e["n"]) if op[t] > op[tl] + 0.15]; tr_ = rel[0] if rel else e["n"] - 1
        off = o[tl:tr_] - hd[tl:tr_]
        if len(off) < 5: continue
        dev = np.linalg.norm(off - off[:3].mean(axis=0), axis=1)
        v = np.linalg.norm(np.diff(hd[tl:tr_], axis=0), axis=1) * 15
        out.append(dict(creep_max=100 * float(dev.max()), creep_end=100 * float(dev[-1]), carry_steps=tr_ - tl, vmax=float(v.max()), opening=float(np.median(op[tl:tr_])),
                        rise=100 * float(hd[tl:tr_, 2].max() - hd[max(tl - 30, 0):tl, 2].min())))
    return out


print("## C1. 운반 중 물체가 손 안에서 얼마나 움직이나 (들린 순간부터 놓기 전까지, 손 대비 물체 위치의 변화)\n")
print("| task · 물체 | 오라클 잡는 방식 | 시범 수 | 시범: 손 안 이동 최대 (cm) 중앙값 [최소~최대] | 시범: 운반 step, 손 최고 속도 (m/s), 손 상승 (cm) | 시범: 쥔 동안 그리퍼 열림 (1 = 9cm) | 평가(결합 r1·r2) 성공한 운반: 들린 뒤 10 / 30 step 의 손 안 이동 중앙값 (cm) | 평가 운반 실패: 같은 값 |\n|---|---|---|---|---|---|---|---|")
HOW = {"T1": "수직 손, 테두리 12mm", "T2": "기울어진 READY 손, 테두리 3mm", "T8": "수직 손, 테두리 12mm", "T9": "수직 손, 테두리 12mm", "T7": "(T7 계획)", "T3": "위에서 병 윗부분 3cm", "T10": "위에서 캔 윗부분 3cm"}
C = json.loads((RUNS / "logs/d1/carry.json").read_text())
for task, obj in CARRY:
    folder = EXP / "T7_grasp55" if task == "T7" else DATA / task
    D = demo_carry(folder, task, obj)
    rows = [r for r in C.get(f"{task}|{obj}|결합", []) if r.get("lifted")]
    ok = [r for r in rows if r["ok"]]; tr = [r for r in rows if r["stage"] == "transport"]
    print(f"| {task} {obj} | {HOW[task]} | {len(D)} | {rng([d['creep_max'] for d in D])} | {med([d['carry_steps'] for d in D], '{:.0f}')}, {med([d['vmax'] for d in D])}, {med([d['rise'] for d in D], '{:.0f}')} | {med([d['opening'] for d in D])} | "
          f"{med([r['creep_10'] for r in ok])} / {med([r['creep_30'] for r in ok])} (n={len(ok)}) | {med([r['creep_10'] for r in tr])} / {med([r['creep_30'] for r in tr])} (n={len(tr)}) |")

print("\n## C2. 시범의 끝 상태와 기준 사이 여유 (failure_analysis.py 의 기준값)\n")
print("| task | 지표 | 기준 | 시범 수 | 시범 끝 값: 중앙값 [최소~최대] | 기준까지 가장 얇은 여유 |\n|---|---|---|---|---|---|")


def att(folder):
    root = folder / "oracle_raw_meta"; root = root if root.is_dir() else folder / "oracle_raw"
    return [json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines()]


def jv(a, name):
    for k, d in a["final_state"]["joints"].items():
        if name in d: return d[name]
    return None


def dist(a, o1, o2):
    ob = a["final_state"]["objects"]; return float(np.linalg.norm(np.array(ob[o1][:2]) - np.array(ob[o2][:2])))


SPEC = [("T1", DATA / "T1", "그릇–접시 중심 거리 (cm)", 6.5, lambda a: 100 * dist(a, "bowl", "plate"), "max"),
        ("T2", DATA / "T2", "그릇–접시 중심 거리 (cm)", 8.0, lambda a: 100 * dist(a, "bowl", "plate"), "max"),
        ("T3", DATA / "T3", "케첩–바구니 중심 거리 (cm)", 10.0, lambda a: 100 * dist(a, "ketchup", "basket"), "max"),
        ("T8", DATA / "T8", "가운데 그릇–뒤 그릇 거리 (cm)", 14.0, lambda a: 100 * dist(a, "middle_bowl", "back_bowl"), "max"),
        ("T10", DATA / "T10", "수프 캔–바구니 거리 (cm)", 10.0, lambda a: 100 * dist(a, "alphabet_soup", "basket"), "max"),
        ("T10", DATA / "T10", "토마토 소스–바구니 거리 (cm)", 10.0, lambda a: 100 * dist(a, "tomato_sauce", "basket"), "max"),
        ("T4 (H2 시범)", EXP / "T4_pull20", "서랍 열림 (cm)", 11.48, lambda a: 100 * jv(a, "StorageFurniture136_Drawer001_joint"), "min"),
        ("T4 (기존 시범)", DATA / "T4", "서랍 열림 (cm)", 11.48, lambda a: 100 * jv(a, "StorageFurniture136_Drawer001_joint"), "min"),
        ("T5", DATA / "T5", "전자레인지 문 각도 (rad)", 0.942, lambda a: jv(a, "microjoint"), "min"),
        ("T6", DATA / "T6", "손잡이 회전 (rad)", 0.35, lambda a: jv(a, "knob_center_joint"), "min"),
        ("T7 (H3 시범)", EXP / "T7_grasp55", "서랍 열림 (cm)", 6.89, lambda a: 100 * jv(a, "StorageFurniture136_Drawer001_joint"), "min"),
        ("T9", DATA / "T9", "아래 서랍 남은 열림 (mm)", 1.15, lambda a: 1000 * jv(a, "StorageFurniture136_Drawer003_joint"), "max")]
for task, folder, name, th, fn, side in SPEC:
    try:
        A = [a for a in att(folder) if a.get("saved")]; v = []
        for a in A:
            try:
                x = fn(a)
                if x is not None: v.append(x)
            except Exception: pass
        if not v:
            print(f"| {task} | {name} | {th} | {len(A)} | (끝 상태 기록에 값 없음) | - |"); continue
        worst = max(v) if side == "max" else min(v); margin = (th - worst) if side == "max" else (worst - th)
        print(f"| {task} | {name} | {'<' if side == 'max' else '>='} {th} | {len(v)} | {rng(v)} | {margin:+.2f} ({100 * margin / th:+.0f}%) |")
    except Exception as ex:
        print(f"| {task} | {name} | {th} | error {ex} |")
print("\n주의: 시범의 끝 = success_original 이 켜진 순간이라, 관절은 그 뒤 더 움직였을 수 있다(예: 문을 계속 여는 중).")

print("\n## C3. 오라클 수집에서 실패한 seed\n")
print("| 수집 | 시도 | 저장 | 실패 seed (실패 단계: 가장 큰 이동 오차) |\n|---|---|---|---|")
for name, folder in [(f"T{i}", DATA / f"T{i}") for i in range(1, 11)] + [("T4_pull20", EXP / "T4_pull20"), ("T7_grasp55", EXP / "T7_grasp55"), ("T3_extra50", EXP / "T3_extra50"), ("T10_measure50", EXP / "T10_measure50"), ("T3_recover50 (H7)", EXP / "T3_recover50")]:
    try:
        A = att(folder)
    except Exception as ex:
        print(f"| {name} | (기록 없음) |"); continue
    bad = [a for a in A if not a.get("saved")]
    txt = "; ".join(f"{a['seed']} ({a.get('failure_stage')}: " + (max(((m[0], m[1]) for m in a.get('moves', [])), key=lambda x: x[1], default=('-', 0))[0] + f" {100 * max((m[1] for m in a.get('moves', [])), default=0):.0f}cm" ) + (", 자기 접촉" if a.get("self_contacts") else "") + ")" for a in bad)
    print(f"| {name} | {len(A)} | {sum(bool(a.get('saved')) for a in A)} | {txt or '없음'} |")
