"""H7 gate 1: check T3 "recovery" demonstrations (ORACLE_RECOVER_TASKS=T3) against the baseline demonstration of the same seed.
  python h7_demo_check.py <folder with oracle_raw> [seed ...]      exit 0 if every seed PASSes
PASS = saved, no robot self-contact, bottle moved < 0.3 cm before the close command (baseline demonstrations: max 0.15 cm),
the hand holds the offset point over frames 50..53 (moves < 0.3 cm), the measured offset is 1.5-4 cm (+-0.3 cm),
the hand is within 0.3 cm (horizontal) of the baseline demonstration's hand-to-bottle position at the close, frames < 600 (horizon 760).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg

folder = Path(sys.argv[1]); BASE = Path.home() / "datasets/vla_lab/T3"


def load(folder):
    root = folder / "oracle_raw"; root = root if root.is_dir() else folder / "oracle_raw_meta"
    att = [json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines()]
    order = [p.parent.name for p in sorted(root.glob("episode-*/success_state.jsonl"))]
    eps = dg.load_demos(folder, "T3", "ketchup", "first")
    by_raw = dict(zip(order, eps))
    return {a["seed"]: (a, by_raw.get(a.get("raw"))) for a in att}


new, base = load(folder), load(BASE)
ok_all = True; rows = []
for s in ([int(x) for x in sys.argv[2:]] or sorted(new)):
    if s not in new:
        print(f"seed {s}: not attempted"); ok_all = False; continue
    a, e = new[s]; b, eb = base.get(s, (None, None)); why = []
    if not a.get("saved") or e is None or not e["close"]:
        print(f"seed {s}: FAIL not saved ({a.get('failure_stage')}) | frames {a.get('frames')} | moves {[(m[0], round(100*m[1],1)) for m in a.get('moves', [])]} | self contacts {a.get('self_contacts')}"); ok_all = False; continue
    if a.get("self_contacts"): why.append(f"self contact {a['self_contacts']}")
    i, h, _ = e["close"]; tcp = e["tcp"][h]; obj = e["obj"]
    hold = tcp[50, :2]; goal = tcp[i, :2]; off = 100 * (hold - goal); r = float(np.linalg.norm(off))
    near = np.where((np.linalg.norm(tcp[:51, :2] - hold, axis=1) < 0.003) & (np.abs(tcp[:51, 2] - tcp[50, 2]) < 0.003))[0]
    arrive = int(near[0]) if len(near) else -1
    drift = 100 * float(np.linalg.norm(tcp[50:54, :2] - hold, axis=1).max())
    after = np.where(np.linalg.norm(tcp[54:i + 1, :2] - goal, axis=1) < 0.005)[0]
    corrected = 54 + int(after[0]) if len(after) else -1
    moved = 100 * float(np.linalg.norm(obj[:i + 1, :2] - obj[0, :2], axis=1).max())
    dz_hold = 100 * float(tcp[50, 2] - tcp[i, 2])
    rel = tcp[i, :2] - obj[i, :2]
    if eb is not None and eb["close"]:
        ib, hb, _ = eb["close"]; relb = eb["tcp"][hb][ib, :2] - eb["obj"][ib, :2]; dgrasp = 100 * float(np.linalg.norm(rel - relb))
        if dgrasp >= 0.3: why.append(f"hand at the close is {dgrasp:.2f} cm from the baseline's hand-to-bottle position")
    else:
        ib, dgrasp = None, float("nan")
    if moved >= 0.3: why.append(f"bottle moved {moved:.2f} cm before the close")
    if drift >= 0.3: why.append(f"hand moved {drift:.2f} cm during frames 50..53")
    if not (1.2 <= r <= 4.3): why.append(f"offset {r:.2f} cm outside 1.5-4 cm")
    if a["frames"] >= 600: why.append(f"{a['frames']} frames")
    extra = sorted(set(a.get("scene_contacts", {})) - set((b or {}).get("scene_contacts", {})))
    rows.append(dict(seed=s, frames=a["frames"], base_frames=b["frames"] if b and b.get("saved") else None, close=i, base_close=ib, arrive=arrive, corrected=corrected, r=r, moved=moved))
    print(f"seed {s}: {'PASS' if not why else 'FAIL'} | frames {a['frames']} (baseline {b.get('frames') if b and b.get('saved') else '-'}) | offset measured at frame 50: x {off[0]:+.2f} y {off[1]:+.2f} cm (r {r:.2f}), "
          f"hand {dz_hold:.1f} cm above the grasp height | at the offset point from frame {arrive}, moves {drift:.2f} cm over frames 50..53, on the real stand-by point (0.5 cm) at frame {corrected} | "
          f"close command at frame {i} (baseline {ib}) | bottle moved before the close {moved:.2f} cm | hand vs baseline grasp position {dgrasp:.2f} cm | "
          f"scene contacts not in the baseline: {[(k.split('|')[0] + '|' + k.split('/')[-1], a['scene_contacts'][k]['frames']) for k in extra] or 'none'}" + ("" if not why else " | " + " ; ".join(why)))
    ok_all &= not why
if rows:
    f = [r["frames"] for r in rows]; c = [r["close"] for r in rows]
    print(f"SUMMARY n {len(rows)} | frames min/median/max {min(f)}/{int(np.median(f))}/{max(f)} (horizon 760) | close frame min/median/max {min(c)}/{int(np.median(c))}/{max(c)} | arrival at the offset point {min(r['arrive'] for r in rows)}..{max(r['arrive'] for r in rows)} | "
          f"corrected by frame {min(r['corrected'] for r in rows)}..{max(r['corrected'] for r in rows)} | offset r {min(r['r'] for r in rows):.2f}..{max(r['r'] for r in rows):.2f} cm | bottle moved max {max(r['moved'] for r in rows):.2f} cm | {'ALL PASS' if ok_all else 'NOT ALL PASS'}")
sys.exit(0 if ok_all else 1)
