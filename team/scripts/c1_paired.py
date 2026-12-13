"""C1 (records only): the same evaluation seed in two rounds of the same model. Evaluation calls torch.manual_seed(seed)
per episode, so both rounds start from the same noise stream; what differs is whatever the simulator / renderer does not repeat.
Per target: pairs with a close in both rounds; difference of the hand position at the close command (x, y), of the close step,
of the object's initial position; success flips.   python c1_paired.py > ../logs/c1_paired.md
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
RUNS = Path.home() / "vla_lab_runs"
TARGETS = [("T3 케첩", "T3", "ketchup", "first"), ("T10 수프 캔 (첫째)", "T10", "alphabet_soup", "first"), ("T10 토마토 소스 (둘째)", "T10", "tomato_sauce", "nearest"),
           ("T2 그릇", "T2", "bowl", "first"), ("T9 그릇", "T9", "bowl", "first")]
MODELS = [("baseline", "eval_baseline_r1", "eval_baseline_r2"), ("결합 모델", "eval_combo_r1", "eval_combo_r2")]
sd2 = lambda v: float(np.std(v) / np.sqrt(2))
rob = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(2))
print("| 대상 | 모델 | 짝 (둘 다 닫음) | 물체 초기 위치 차이 최대 (mm) | 닫는 순간 손 x 차이: 표준편차/√2, 견고한 값 (cm) | 손 y 차이: 표준편차/√2, 견고한 값 (cm) | 손 수평 차이: 중앙값 [10~90%] (cm) | 0.3cm 안으로 같은 짝 / 2cm 넘게 다른 짝 | 닫는 step 차이: 중앙값, 최대 | 성공 r1 / r2 | 성공이 뒤집힌 seed |\n|---|---|---|---|---|---|---|---|---|---|---|")
OUT = {}
for label, task, obj, which in TARGETS:
    for mname, a, b in MODELS:
        try:
            A = {e["seed"]: e for e in dg.load_eval(RUNS / a, task, obj, which)}; B = {e["seed"]: e for e in dg.load_eval(RUNS / b, task, obj, which)}
        except Exception as ex:
            print(f"| {label} | {mname} | error {ex} |"); continue
        common = sorted(set(A) & set(B)); d = []; dstep = []; o0 = []
        for s in common:
            o0.append(1000 * float(np.linalg.norm(A[s]["obj"][0, :2] - B[s]["obj"][0, :2])))
            if A[s]["close"] and B[s]["close"]:
                ia, ha, _ = A[s]["close"]; ib, hb, _ = B[s]["close"]
                d.append(100 * (A[s]["tcp"][ha][ia, :2] - B[s]["tcp"][hb][ib, :2])); dstep.append(abs(ia - ib))
        d = np.array(d); n = np.linalg.norm(d, axis=1)
        flips = sum((A[s]["src"] == "ok") != (B[s]["src"] == "ok") for s in common)
        OUT[f"{label}|{mname}"] = dict(n=len(d), sd_x=sd2(d[:, 0]), sd_y=sd2(d[:, 1]), rob_x=rob(d[:, 0]), rob_y=rob(d[:, 1]), med=float(np.median(n)), flips=flips, pairs=len(common))
        print(f"| {label} | {mname} | {len(d)}/{len(common)} | {max(o0):.2f} | {sd2(d[:, 0]):.2f}, {rob(d[:, 0]):.2f} | {sd2(d[:, 1]):.2f}, {rob(d[:, 1]):.2f} | {np.median(n):.2f} [{np.percentile(n, 10):.2f}~{np.percentile(n, 90):.2f}] | "
              f"{(n < 0.3).sum()} / {(n > 2).sum()} | {int(np.median(dstep))}, {max(dstep)} | {sum(e['src'] == 'ok' for e in A.values())} / {sum(e['src'] == 'ok' for e in B.values())} | {flips}/{len(common)} |")
print("\n견고한 값 = 1.4826×중앙절대편차/√2 (크게 갈린 몇 짝에 덜 끌림). 표준편차/√2 = 같은 장면·같은 잡음열을 한 번 다시 돌렸을 때 한 회차가 갖는 흩어짐.")
print("RAW", json.dumps(OUT))
