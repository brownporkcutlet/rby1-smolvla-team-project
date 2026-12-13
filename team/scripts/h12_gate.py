"""H12 oracle gate (T9 closing push commanded deeper): the new demonstrations of seeds 0..9 against the baseline demonstrations of the
same seeds. Rule fixed in logs/predictions_resume_1207.md ("결정과 사전 기록 6").
  python h12_gate.py <folder with oracle_raw> [n_seeds=10]      exit status 0 = gate passed
Checks per seed: saved; drawer opening at the end <= 1.15 mm; the push move's command-minus-reached is larger than the baseline's;
the move log before the closing push equals the baseline's; no self contact; no scene-contact pair the baseline does not have;
the commanded arm joints are inside the joint limits and not closer to them than the baseline's
(the baseline demonstrations already command one joint exactly at its limit: margin 0.000).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
BASE = Path.home() / "datasets/vla_lab/T9"
folder = Path(sys.argv[1]).expanduser(); N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
raw = lambda f: (f / "oracle_raw") if (f / "oracle_raw").is_dir() else (f / "oracle_raw_meta")
att = lambda f: {json.loads(l)["seed"]: json.loads(l) for l in (raw(f) / "oracle_attempts.jsonl").read_text().splitlines()}
new, base = att(folder), att(BASE)
model = dg.MODEL.model
lim = {n: (model.lowerPositionLimit[model.joints[model.getJointId(n)].idx_q], model.upperPositionLimit[model.joints[model.getJointId(n)].idx_q]) for n in dg.ARM14}


def last_push(a):
    i = max(k for k, m in enumerate(a["moves"]) if m[0] == "drawer:push")
    return i, a["moves"][i]


def drawer_end(a):
    return 1000 * max(v for d in a["final_state"]["joints"].values() for v in d.values())


def joint_margin(f, a):
    ep = raw(f) / a["raw"]; names = json.loads((ep / "episode.json").read_text())["joint_names"]; act = np.load(ep / "trajectory.npz")["action"]
    m = np.inf
    for n in dg.ARM14:
        v = act[:, names.index(n)]; lo, hi = lim[n]; m = min(m, float((v - lo).min()), float((hi - v).min()))
    return m


ok_all = True; rows = []
print("| seed | 저장 | frame (기존) | 서랍 최종 열림 mm (기존) | 밀기 명령 − 도달 cm (기존) | 밀기 전 이동 기록 | 자기 접촉 | 새 장면 접촉 | 관절 한계까지 최소 rad (기존) | 판정 |\n|---|---|---|---|---|---|---|---|---|---|")
for s in range(N):
    a, b = new.get(s), base.get(s); why = []
    if a is None:
        print(f"| {s} | 기록 없음 | | | | | | | | 실패 |"); ok_all = False; continue
    if not a.get("saved"):
        print(f"| {s} | 실패 ({a.get('failure_stage')}) | {a.get('frames')} | | | | | | | 실패 |"); ok_all = False; continue
    i, mv = last_push(a); ib, mb = last_push(b)
    d, db = drawer_end(a), drawer_end(b)
    same = a["moves"][:i] == b["moves"][:ib]
    newpairs = sorted(set(a["scene_contacts"]) - set(b["scene_contacts"]))
    jm = joint_margin(folder, a); jb = joint_margin(BASE, b)
    if d > 1.15: why.append("서랍 덜 닫힘")
    if not mv[1] > mb[1]: why.append("명령 − 도달이 늘지 않음")
    if not same: why.append("밀기 전 이동이 다름")
    if a["self_contacts"]: why.append("자기 접촉")
    if newpairs: why.append("새 장면 접촉")
    if jm < -1e-6 or jm < jb - 1e-6: why.append("관절 한계에 기존보다 가까움")
    ok_all &= not why
    rows.append((mv[1], mb[1], d))
    print(f"| {s} | 예 | {a['frames']} ({b['frames']}) | {d:.2f} ({db:.2f}) | {100 * mv[1]:.2f} ({100 * mb[1]:.2f}) | {'같음' if same else '다름'} | {'있음' if a['self_contacts'] else '없음'} | {', '.join(newpairs) or '없음'} | {jm:.3f} ({jb:.3f}) | {'통과' if not why else '; '.join(why)} |")
if rows:
    r = np.array(rows)
    print(f"\n명령 − 도달 중앙값 {100 * np.median(r[:, 0]):.2f} cm (기존 {100 * np.median(r[:, 1]):.2f}), 서랍 최종 열림 최대 {r[:, 2].max():.2f} mm.")
print(f"\n관문: {'통과' if ok_all else '통과 못 함'} ({len(rows)}/{N} 저장)")
sys.exit(0 if ok_all else 1)
