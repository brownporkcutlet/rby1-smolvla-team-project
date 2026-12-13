"""Check T10 demonstrations collected with ORACLE_T10_GRASP_AXIS=y against the baseline demonstration of the same seed.

  python h4_demo_check.py <raw_root> [seed ...]       (no seeds: every attempt in the folder)   exit 0 if all PASS

PASS = saved (success_original true at the end), no robot self-contact, the same sequence of oracle moves as the
baseline demonstration of that seed up to and including the last retreat (so the success is not an early verdict and
both cans went through carry / place / release), every move reached its target (position error < 1.5 cm), and both
cans end inside the basket (within 7 cm of its centre horizontally). Scene contacts that the baseline demonstration of
the same seed does not have are listed (not a failure by themselves).
"""
import json, sys
from pathlib import Path
import numpy as np

BASE = Path.home() / "datasets/vla_lab/T10/oracle_raw_meta"


def attempts(root):
    return {json.loads(l)["seed"]: json.loads(l) for l in (Path(root) / "oracle_attempts.jsonl").read_text().splitlines()}


new, base = attempts(sys.argv[1]), attempts(BASE)
seeds = [int(s) for s in sys.argv[2:]] or sorted(new)
allok = True
for s in seeds:
    a, b = new.get(s), base.get(s)
    if a is None:
        print(f"seed {s}: not attempted"); allok = False; continue
    why = []
    if not a.get("saved"):
        why.append(f"not saved (failure stage {a.get('failure_stage')})")
    if a.get("self_contacts"):
        why.append(f"self contact {a['self_contacts']}")
    mv = [m[0] for m in a.get("moves", [])]
    if b is not None and b.get("saved"):
        mb = [m[0] for m in b["moves"]]
        if mv != mb:
            why.append(f"move sequence differs from the baseline: {mv} vs {mb}")
    else:
        need = [f"{o}:{st}" for o in ("alphabet_soup", "tomato_sauce") for st in ("pregrasp", "lift", "carry", "place", "release_up", "retreat")]
        if [m for m in need if m not in mv]:
            why.append(f"moves missing: {[m for m in need if m not in mv]}")
    worst = max((m[1] for m in a.get("moves", [])), default=float("nan"))
    if worst >= 0.015:
        why.append(f"a move ended {100 * worst:.1f} cm from its target: {[m[0] for m in a['moves'] if m[1] >= 0.015]}")
    ob = a.get("final_state", {}).get("objects", {})
    d = {o: float(np.linalg.norm(np.array(ob[o][:2]) - np.array(ob["basket"][:2]))) for o in ("alphabet_soup", "tomato_sauce")} if "basket" in ob else {}
    if not d or max(d.values()) > 0.07:
        why.append(f"a can is not in the basket: distances to the basket centre {d}")
    extra = sorted(set(a.get("scene_contacts", {})) - set((b or {}).get("scene_contacts", {})))
    dist = " ".join(f"{k} {100 * v:.1f}cm" for k, v in d.items())
    ex = "; ".join("%s (%d frames, max impulse %.3f)" % (k, a["scene_contacts"][k]["frames"], a["scene_contacts"][k]["max_impulse"]) for k in extra)
    print(f"seed {s}: {'PASS' if not why else 'FAIL'} | frames {a.get('frames')} (baseline {b.get('frames') if b else '-'}) | largest move error {100 * worst:.2f} cm | "
          f"can to basket centre: {dist} | contacts the baseline does not have: {ex or 'none'}" + ("" if not why else " | " + " ; ".join(why)))
    allok &= not why
sys.exit(0 if allok else 1)
