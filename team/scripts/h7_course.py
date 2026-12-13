"""Time course of the hand's horizontal error from step 50 until the close (T3 evaluations), per model.
  python h7_course.py TAG [TAG ...]
Error = hand minus (bottle's current position + the demonstrated grasp offset). Per step: median of |x error|, |y error| and of the
horizontal distance, and the hand height above the grasp height, over the episodes that have not closed yet at that step."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab/T3"
demos = [e for e in dg.load_demos(DATA, "T3", "ketchup", "first") if e["close"]]
ref0 = np.mean([dg.rel(e, e["close"][0]) for e in demos], axis=0)


def rel(e, s):      # like dg.rel, but also for an episode that never closed (T3 is grasped with the left hand)
    t = e["tcp"]["left"][s]; o = e["obj"][s]
    return np.array([t[0] - o[0], t[1] - o[1], t[2]])

STEPS = [40, 50, 60, 70, 80, 90, 100, 110, 120, 140, 170, 200, 300]
print("칸: |x 오차| / |y 오차| / 수평 거리 (cm 중앙값), 손 높이(잡는 높이 위 cm), 아직 닫지 않은 episode 수\n")
print("| 모델 | " + " | ".join(f"step {s}" for s in STEPS) + " | 닫는 순간 | 닫지 않고 끝남 |\n|---|" + "---|" * (len(STEPS) + 2))
for tag in sys.argv[1:]:
    eps = dg.load_eval(RUNS / tag, "T3", "ketchup", "first"); cells = []
    for s in STEPS:
        live = [e for e in eps if (e["close"] and e["close"][0] > s) or (not e["close"] and e["n"] > s)]
        if len(live) < 3:
            cells.append(f"- (n={len(live)})"); continue
        v = np.array([100 * (rel(e, s) - ref0) for e in live])
        cells.append(f"{np.median(np.abs(v[:, 0])):.1f} / {np.median(np.abs(v[:, 1])):.1f} / {np.median(np.linalg.norm(v[:, :2], axis=1)):.1f}, +{np.median(v[:, 2]):.1f}, n={len(live)}")
    c = np.array([100 * (rel(e, e["close"][0]) - ref0) for e in eps if e["close"]])
    last = f"{np.median(np.abs(c[:, 0])):.1f} / {np.median(np.abs(c[:, 1])):.1f} / {np.median(np.linalg.norm(c[:, :2], axis=1)):.1f} (n={len(c)})" if len(c) else "-"
    print(f"| {tag} | " + " | ".join(cells) + f" | {last} | {sum(not e['close'] for e in eps)} |")
