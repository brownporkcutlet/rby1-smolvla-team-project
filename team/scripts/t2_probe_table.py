"""Table of the T2 rim-pinch probe: python t2_probe_table.py <probe folder> [...]"""
import json, sys
from pathlib import Path
for folder in sys.argv[1:]:
    rows = [json.loads(l) for l in (Path(folder).expanduser() / "summary.jsonl").read_text().splitlines()]
    print(f"\n{folder}: {len(rows)} cells (seed {rows[0]['seed']})")
    print("| bite depth | shift across the rim x / height z (cm) | held to the end of the carry | bowl rise after lift / at the end (cm) | gripper opening after closing / at the end | hand minus target at the close x,y,z (cm) | bowl pushed before the close (cm) | self contact |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {1000*r['depth']:.0f} mm | {100*r['dx']:+.1f} / {100*r['dz']:+.1f} | {'YES' if r.get('held_to_end') else 'no'} | {r.get('rise_after_lift_cm')} / {r.get('rise_end_cm')} | "
              f"{r.get('opening_after_close')} / {r.get('opening_end')} | {r.get('tcp_minus_target_at_close_cm')} | {r.get('pushed_before_close_cm')} | {r['self_contacts'] or '-'} |")
    for d in sorted({r["depth"] for r in rows}):
        R = [r for r in rows if r["depth"] == d]
        ok = [(100 * r["dx"], 100 * r["dz"]) for r in R if r.get("held_to_end")]
        print(f"depth {1000*d:.0f} mm: held in {len(ok)} of {len(R)} cells: {ok}")
