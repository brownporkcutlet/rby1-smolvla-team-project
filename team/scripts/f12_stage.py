"""Plan 52-13 (2026-12-12 04:25): F12 is evaluated in stages. Keeps only T3, T10, T2, T9 of eval_f12_r1 in the job list (in that
order, at the place of its first line); the other six are added later by stage_finish.sh when the four sum to >= 155.
CAS + atomic replace; prints what it did.   python f12_stage.py <eval_jobs.txt>"""
import sys
from pathlib import Path
p = Path(sys.argv[1]); old = p.read_text()
rows = [l for l in old.splitlines() if l.strip()]
FIRST = ["eval_f12_r1 " + t for t in "T3 T10 T2 T9".split()]
idx = [k for k, l in enumerate(rows) if l.startswith("eval_f12_r1 ")]
if not idx:
    sys.exit("no eval_f12_r1 lines")
done_or_running = [l for l in FIRST if l not in rows]          # a stage-1 line already taken by the dispatcher is not put back
keep = [l for l in FIRST if l in rows]
dropped = [rows[k] for k in idx if rows[k] not in FIRST]
new = rows[:idx[0]] + keep + [l for k, l in enumerate(rows) if k > idx[0] and not l.startswith("eval_f12_r1 ")]
if new == rows:
    print("already staged"); sys.exit(0)
if p.read_text() != old:
    sys.exit("queue changed while editing: run again")
tmp = p.with_name(p.name + ".f12stage"); tmp.write_text("\n".join(new) + "\n"); tmp.replace(p)
print(f"kept {keep}; removed {dropped}; not in list (already taken) {done_or_running}")
