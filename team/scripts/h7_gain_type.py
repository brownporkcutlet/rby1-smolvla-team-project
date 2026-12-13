"""[A] What is the gain 0.25 of the H7 model's correction? Records only (T3 evaluations already run).
(i) absolute: hand after the correction = mean + g*(bottle - mean), independent of where the hand was -> coefficient on the hand's earlier position ~ 0
(ii) relative: hand after = hand before + g*(bottle - hand before) -> coefficient on the hand's earlier position ~ 1 - g
Per axis (robot frame x = forward, y = left): hand_after = a*bottle + b*hand_before + c, bottle = its initial position, hand_before = mean over
steps 45..50, hand_after = at the close command (and just before the descent: the last step with the hand less than 2 cm below its step-50 height).
Episodes where the bottle moved <= 1 cm before the close. 95% intervals: bootstrap over episodes (4000).
  python h7_gain_type.py > ../logs/h7/gain_type.md
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab/T3"
rng = np.random.default_rng(0)
demos = [e for e in dg.load_demos(DATA, "T3", "ketchup", "first") if e["close"]]
ref0 = np.mean([dg.rel(e, e["close"][0]) for e in demos], axis=0)


def fit(X, y):
    A = np.c_[X, np.ones(len(y))]
    co = np.linalg.lstsq(A, y, rcond=None)[0]; r = y - A @ co
    return co, 1 - r.var() / y.var()


def boot(X, y, n=4000):
    co, r2 = fit(X, y); B = []
    for _ in range(n):
        k = rng.integers(0, len(y), len(y)); B.append(fit(X[k], y[k])[0])
    B = np.array(B)
    return co, np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0), r2


def load(tag):
    out = []
    for e in dg.load_eval(RUNS / tag, "T3", "ketchup", "first"):
        if not e["close"]: continue
        i, h, _ = e["close"]; t = e["tcp"][h]; o = e["obj"]
        d = dict(seed=e["seed"], close=i, obj=o[0, :2] + ref0[:2], hand_close=t[i, :2], pushed=np.linalg.norm(o[i, :2] - o[0, :2]) > 0.01, ok=e["src"] == "ok")
        if i > 52:
            d["hand_before"] = t[45:51, :2].mean(0)
            low = [s for s in range(50, i + 1) if t[s, 2] < t[50, 2] - 0.02]; s1 = (low[0] - 1) if low else i
            d["hand_predescent"] = t[s1, :2]; d["s1"] = s1
        out.append(d)
    return out


f = lambda c, lo, hi: f"{c:+.2f} [{lo:+.2f}, {hi:+.2f}]"
print("# [A] H7 모델의 보정 이득 0.25 는 절대 위치형인가 상대 보정형인가 (T3 평가 기록, 병이 닫기 전에 1cm 넘게 밀리지 않은 episode)\n")
E = load("eval_diagH7_r1"); U = [d for d in E if not d["pushed"] and "hand_before" in d]
print(f"H7 모델(eval_diagH7_r1): 닫은 episode {len(E)}, 그중 안 밀림 {len(U)}. 손 위치는 로봇 기준 x(앞뒤), y(좌우). 병 위치 = 처음 위치 + 시범의 잡는 점 오프셋.\n")
print("## 1. 손 위치(바로잡은 뒤) = a×병 위치 + b×손 위치(step 45~50) + c\n")
print("| 바로잡은 뒤의 시점 | 축 | n | a: 병 위치 계수 [95%] | b: 바로잡기 전 손 위치 계수 [95%] | R² | 병·손(전) 상관 |\n|---|---|---|---|---|---|---|")
for key, name in (("hand_close", "닫는 순간"), ("hand_predescent", "하강 시작 직전")):
    for ax, an in ((0, "x"), (1, "y")):
        X = np.array([[d["obj"][ax], d["hand_before"][ax]] for d in U]); y = np.array([d[key][ax] for d in U])
        co, lo, hi, r2 = boot(X, y)
        print(f"| {name} | {an} | {len(y)} | {f(co[0], lo[0], hi[0])} | {f(co[1], lo[1], hi[1])} | {r2:.2f} | {np.corrcoef(X[:, 0], X[:, 1])[0, 1]:+.2f} |")
print(f"\n하강 시작 직전 = 손이 step 50 높이보다 2cm 내려가기 직전 step (중앙값 step {int(np.median([d['s1'] for d in U]))}).")
print("\n같은 회귀, 밀린 episode 포함 전체:\n\n| 시점 | 축 | n | a [95%] | b [95%] | R² |\n|---|---|---|---|---|---|")
A_ = [d for d in E if "hand_before" in d]
for ax, an in ((0, "x"), (1, "y")):
    X = np.array([[d["obj"][ax], d["hand_before"][ax]] for d in A_]); y = np.array([d["hand_close"][ax] for d in A_])
    co, lo, hi, r2 = boot(X, y); print(f"| 닫는 순간 | {an} | {len(y)} | {f(co[0], lo[0], hi[0])} | {f(co[1], lo[1], hi[1])} | {r2:.2f} |")
print("\n## 2. 보정량으로 다시 쓰면: (닫는 순간 손 − 전 손) = g×(병 − 전 손) + c  (상대 보정형이면 이 한 변수로 설명됨)\n")
print("| 축 | n | g [95%] | R² | 절대 위치형 대안: (닫는 순간 손) = a×병 + c 의 a [95%], R² |\n|---|---|---|---|---|")
for ax, an in ((0, "x"), (1, "y")):
    need = np.array([[d["obj"][ax] - d["hand_before"][ax]] for d in U]); mv = np.array([d["hand_close"][ax] - d["hand_before"][ax] for d in U])
    co, lo, hi, r2 = boot(need, mv)
    X = np.array([[d["obj"][ax]] for d in U]); y = np.array([d["hand_close"][ax] for d in U]); c2, l2, h2, r22 = boot(X, y)
    print(f"| {an} | {len(mv)} | {f(co[0], lo[0], hi[0])} | {r2:.2f} | {f(c2[0], l2[0], h2[0])}, {r22:.2f} |")
print("\n## 3. 첫 chunk 의 조준: 손 위치 = a×병 위치 + c\n")
print("| 모델 | 시점 | 축 | n (안 밀림) | a [95%] | R² | 잔차 표준편차 (cm) |\n|---|---|---|---|---|---|---|")
rows = [("H7 모델", U, "hand_before", "step 45~50 (대기 중)")]
for tag, name in (("eval_diagS0_r1", "S0 대조"), ("eval_baseline_r1", "baseline r1"), ("eval_baseline_r2", "baseline r2"), ("eval_combo_r1", "결합 r1"), ("eval_combo_r2", "결합 r2")):
    rows.append((name, [d for d in load(tag) if not d["pushed"]], "hand_close", "닫는 순간"))
for name, D, key, when in rows:
    for ax, an in ((0, "x"), (1, "y")):
        X = np.array([[d["obj"][ax]] for d in D]); y = np.array([d[key][ax] for d in D]); co, lo, hi, r2 = boot(X, y)
        res = y - (co[0] * X[:, 0] + co[1])
        print(f"| {name} | {when} | {an} | {len(y)} | {f(co[0], lo[0], hi[0])} | {r2:.2f} | {100 * res.std():.1f} |")
print("\n## 4. H7 모델: 닫는 순간 손 오차(손 − 병) 를 병 위치(평균에서 벗어난 양)에 회귀한 기울기 (절대 위치형이면 약 −0.75)\n")
print("| 축 | n | 기울기 [95%] | R² | 병 위치 표준편차 (cm) | 오차 표준편차 (cm) |\n|---|---|---|---|---|---|")
for ax, an in ((0, "x"), (1, "y")):
    X = np.array([[d["obj"][ax] - np.mean([q["obj"][ax] for q in U])] for d in U]); y = np.array([d["hand_close"][ax] - d["obj"][ax] for d in U]); co, lo, hi, r2 = boot(X, y)
    print(f"| {an} | {len(y)} | {f(co[0], lo[0], hi[0])} | {r2:.2f} | {100 * X.std():.1f} | {100 * y.std():.1f} |")
e0 = np.array([np.linalg.norm(d["hand_before"] - d["obj"]) for d in U]); e1 = np.array([np.linalg.norm(d["hand_close"] - d["obj"]) for d in U])
print(f"\n안 밀린 {len(U)}회: 수평 오차 중앙값 step 45~50 {100 * np.median(e0):.1f}cm → 닫는 순간 {100 * np.median(e1):.1f}cm, 2.5cm 안 {(e0 < 0.025).sum()} → {(e1 < 0.025).sum()}.")
