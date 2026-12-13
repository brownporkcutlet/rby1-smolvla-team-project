"""Check T2 demonstrations collected with another bite depth against the baseline demonstration of the same seed.
  python h6_demo_check.py <raw_root> [seed ...]     exit 0 if all PASS
PASS = saved, no robot self-contact, the same sequence of oracle moves as the baseline (through the last retreat, so
not an early verdict), every move within 1.5 cm of its target, and the bowl ends within 1 cm of where the baseline
demonstration of that seed leaves it.
"""
import json, sys
from pathlib import Path
import numpy as np
BASE = Path.home() / "datasets/vla_lab/T2/oracle_raw_meta"
att = lambda r: {json.loads(l)["seed"]: json.loads(l) for l in (Path(r) / "oracle_attempts.jsonl").read_text().splitlines()}
new, base = att(sys.argv[1]), att(BASE)
ok_all = True
for s in ([int(x) for x in sys.argv[2:]] or sorted(new)):
    a, b = new.get(s), base.get(s); why = []
    if a is None:
        print(f"seed {s}: not attempted"); ok_all = False; continue
    if not a.get("saved"): why.append(f"not saved ({a.get('failure_stage')})")
    if a.get("self_contacts"): why.append(f"self contact {a['self_contacts']}")
    mv = [m[0] for m in a.get("moves", [])]
    if b and b.get("saved") and mv != [m[0] for m in b["moves"]]: why.append(f"moves differ: {mv}")
    worst = max((m[1] for m in a.get("moves", [])), default=float("nan"))
    if worst >= 0.015: why.append(f"move error {100*worst:.1f} cm at {[m[0] for m in a['moves'] if m[1] >= 0.015]}")
    ob = a.get("final_state", {}).get("objects", {}); bo = (b or {}).get("final_state", {}).get("objects", {})
    d_plate = 100 * float(np.linalg.norm(np.array(ob["bowl"][:2]) - np.array(ob["plate"][:2]))) if "bowl" in ob else float("nan")
    d_base = 100 * float(np.linalg.norm(np.array(ob["bowl"]) - np.array(bo["bowl"]))) if "bowl" in ob and "bowl" in bo else float("nan")
    if not (d_base < 1.0): why.append(f"bowl ends {d_base:.1f} cm from the baseline's final position")
    extra = sorted(set(a.get("scene_contacts", {})) - set((b or {}).get("scene_contacts", {})))
    print(f"seed {s}: {'PASS' if not why else 'FAIL'} | frames {a.get('frames')} (baseline {b.get('frames') if b else '-'}) | largest move error {100*worst:.2f} cm | bowl to plate centre {d_plate:.1f} cm, to the baseline's final bowl position {d_base:.2f} cm | "
          f"scene contacts not in the baseline: {[(k.split('|')[0] + '|' + k.split('/')[-1], a['scene_contacts'][k]['frames']) for k in extra] or 'none'}" + ("" if not why else " | " + " ; ".join(why)))
    ok_all &= not why
sys.exit(0 if ok_all else 1)
