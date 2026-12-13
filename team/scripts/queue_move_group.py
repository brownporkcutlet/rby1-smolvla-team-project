"""Move the job lines that match <move-regex> (keeping their order) to just before the first line that matches <before-regex>.
CAS + atomic replace.   python queue_move_group.py <eval_jobs.txt> <move-regex> <before-regex>   (queue_move.py moves one exact line)"""
import re, sys
from pathlib import Path
p = Path(sys.argv[1]); mv = re.compile(sys.argv[2]); bf = re.compile(sys.argv[3])
old = p.read_text(); rows = [l for l in old.splitlines() if l.strip()]
moved = [l for l in rows if mv.search(l)]; rest = [l for l in rows if not mv.search(l)]
i = next((k for k, l in enumerate(rest) if bf.search(l)), None)
if not moved or i is None: sys.exit(f"nothing to do (moved {len(moved)}, target {'found' if i is not None else 'not found'})")
new = rest[:i] + moved + rest[i:]
if new == rows: print("already in place"); sys.exit(0)
if p.read_text() != old: sys.exit("queue changed while editing: run again")
tmp = p.with_name(p.name + ".move"); tmp.write_text("\n".join(new) + "\n"); tmp.replace(p)
print(f"moved {moved} before '{rest[i]}'")
