"""Table of the T10 grasp tolerance probe: python t10_probe_table.py <probe folder> [...]"""
import json, sys
from pathlib import Path
for folder in sys.argv[1:]:
    rows = [json.loads(l) for l in (Path(folder).expanduser() / "summary.jsonl").read_text().splitlines()]
    print(f"\n{folder}: {len(rows)} cells (seed {rows[0]['seed']})")
    print("| closing | shift x / y (cm) | soup can: lifted (rise cm, pushed before close cm, opening held) | tomato sauce: lifted (rise, pushed, opening) | self contact |")
    print("|---|---|---|---|---|")
    for r in rows:
        def cell(o):
            c = r[o]
            if not c.get("reached"):
                return "not reached"
            return f"{'YES' if c['lifted'] else 'no'} ({c.get('rise_min_hold_cm', float('nan')):+.1f}, {c.get('pushed_before_close_cm', float('nan')):.1f}, {c.get('opening_hold', float('nan')):.2f})"
        extra = f"depth {100*r['depth']:.1f}cm" if r.get("depth", 0.03) != 0.03 else ""
        print(f"| {r['axis']} {extra} | {100*r['dx']:+.1f} / {100*r['dy']:+.1f} | {cell('alphabet_soup')} | {cell('tomato_sauce')} | {r['self_contacts'] or '-'} |")
    for ax in sorted({r["axis"] for r in rows}):
        for o in ("alphabet_soup", "tomato_sauce"):
            ok = [(100*r["dx"], 100*r["dy"]) for r in rows if r["axis"] == ax and r[o].get("lifted")]
            print(f"closing {ax}, {o}: lifted in {len(ok)} of {sum(r['axis']==ax for r in rows)} cells: {ok}")
