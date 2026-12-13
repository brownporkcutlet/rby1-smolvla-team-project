"""H14 oracle gate (descent of the top-down grasps starts at a fixed frame, ORACLE_GRASP_TOP_DESCEND_AT): the new demonstrations
of seeds 0..N-1 against the TA demonstrations of the same seeds.
  python h14_gate.py <folder with oracle_raw> <T3|T10> [n_seeds=10]      exit status 0 = gate passed
Per seed: saved wherever the TA oracle saved; every gripper close command at a frame c with 15 <= c mod 50 <= 30 (the next
re-planning boundary is 20..35 frames later, the previous one at least 15 frames earlier); release (open) commands 1..8 frames
before a boundary are counted as a warning only; same sequence of moves and the same final errors (3 mm) as the TA demonstration; no self contact; no new scene contact.
"""
import json, sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1]).expanduser(); TASK = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
BASE = Path.home() / "datasets/vla_lab" / TASK
raw = lambda f: (f / "oracle_raw") if (f / "oracle_raw").is_dir() else (f / "oracle_raw_meta")
afile = lambda f: next(p for p in (raw(f) / "oracle_attempts.jsonl", f / "oracle_attempts.jsonl") if p.exists())
att = lambda f: {json.loads(l)["seed"]: json.loads(l) for l in afile(f).read_text().splitlines()}


def flips(f, a):
    ep = raw(f) / a["raw"]; names = json.loads((ep / "episode.json").read_text())["joint_names"]; act = np.load(ep / "trajectory.npz")["action"]
    out = []
    for n in ("gripper_finger_l2", "gripper_finger_r2"):          # finger target: 0.045 = open, 0 = closed, ramped over a few frames
        v = act[:, names.index(n)]; closed = False                # command frame = where the ramp starts (= the frame the exported
        for t in range(1, len(v)):                                # dataset's 0/1 gripper action flips; the half-way point is 5 frames later)
            if not closed and v[t] < v[t - 1] - 1e-9:
                out.append((t, "C")); closed = True
            elif closed and v[t] > v[t - 1] + 1e-9:
                out.append((t, "O")); closed = False
    return sorted(out)


new, base = att(folder), att(BASE); ok_all = True; closes = []; WARN = [0]
print(f"| seed | 저장 (TA) | frame (TA) | 닫기 명령 frame (TA) | 열기 명령 frame (TA) | 이동 기록 | 자기 접촉 | 새 장면 접촉 | 판정 |\n|---|---|---|---|---|---|---|---|---|")
for s in range(N):
    a, b = new.get(s), base.get(s); why = []
    if a is None:
        print(f"| {s} | 기록 없음 | | | | | | | 실패 |"); ok_all = False; continue
    if not a.get("saved"):
        bad = bool(b and b.get("saved")); ok_all &= not bad
        print(f"| {s} | 실패: {a.get('failure_stage')} (TA {'저장' if b and b.get('saved') else '실패'}) | {a.get('frames')} | | | | | | {'실패' if bad else 'TA 도 실패'} |"); continue
    fa_, fb_ = flips(folder, a), (flips(BASE, b) if b and b.get("saved") else [])
    C = [t for t, k in fa_ if k == "C"]; O = [t for t, k in fa_ if k == "O"]; closes += C
    if any(not 15 <= c % 50 <= 30 for c in C): why.append("닫기가 경계 근처")
    warn = sum(42 <= o % 50 <= 49 for o in O); WARN[0] += warn       # reported, not a failure (re-closing after a release hurt far less in the records)
    same = "-"
    if b and b.get("saved"):
        same_seq = [m[0] for m in a["moves"]] == [m[0] for m in b["moves"]]
        same_err = same_seq and all(abs(x[1] - y[1]) <= 0.003 for x, y in zip(a["moves"], b["moves"]))
        same = "같음" if same_err else ("순서 같음, 오차 다름" if same_seq else "다름")
        if not same_err: why.append("이동 기록이 다름")
        newpairs = sorted(set(a["scene_contacts"]) - set(b["scene_contacts"]))
        if newpairs: why.append("새 장면 접촉")
    else:
        newpairs = []
    if a["self_contacts"]: why.append("자기 접촉")
    ok_all &= not why
    print(f"| {s} | 예 ({'예' if b and b.get('saved') else '실패'}) | {a['frames']} ({b['frames'] if b else '-'}) | {C} ({[t for t, k in fb_ if k == 'C']}) | {O} ({[t for t, k in fb_ if k == 'O']}) | "
          f"{same} | {'있음' if a['self_contacts'] else '없음'} | {', '.join(newpairs) or '없음'} | {'통과' if not why else ', '.join(why)} |")
if closes:
    print(f"\n닫기 명령 frame 을 50 으로 나눈 나머지: {sorted(c % 50 for c in closes)}")
print(f"\n열기(놓기) 명령 뒤 1~8 frame 안에 경계가 오는 경우: {WARN[0]}회 (참고, 판정에는 넣지 않음)")
print(f"\n관문: {'통과' if ok_all else '통과 못 함'}")
sys.exit(0 if ok_all else 1)
