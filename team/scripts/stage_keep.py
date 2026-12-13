"""Keep only the listed tasks of one evaluation tag in the dispatcher's job list (in the given order, at the place of the tag's
first line); the tag's other lines are removed (stage_finish.sh adds them later if the stage-1 rule is met).
CAS + atomic replace.   python stage_keep.py <eval_jobs.txt> <tag> <task> [<task> ...]"""
import sys
from pathlib import Path
p = Path(sys.argv[1]); tag = sys.argv[2]; old = p.read_text()
rows = [l for l in old.splitlines() if l.strip()]
FIRST = [f"{tag} {t}" for t in sys.argv[3:]]
idx = [k for k, l in enumerate(rows) if l.startswith(tag + " ")]
if not idx:
    sys.exit(f"no {tag} lines")
keep = [l for l in FIRST if l in rows]; taken = [l for l in FIRST if l not in rows]
dropped = [rows[k] for k in idx if rows[k] not in FIRST]
new = rows[:idx[0]] + keep + [l for k, l in enumerate(rows) if k > idx[0] and not l.startswith(tag + " ")]
if new == rows:
    print("already staged"); sys.exit(0)
if p.read_text() != old:
    sys.exit("queue changed while editing: run again")
tmp = p.with_name(p.name + ".stagekeep"); tmp.write_text("\n".join(new) + "\n"); tmp.replace(p)
print(f"kept {keep}; removed {dropped}; not in list (already taken) {taken}")
