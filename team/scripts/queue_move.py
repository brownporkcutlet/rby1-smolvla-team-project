"""Move one existing job line of the dispatcher's list before the first line matching a regex (priority change, nothing added).

  python queue_move.py <eval_jobs.txt> "<job line>" <before-regex>
Does nothing when the line is not in the list or nothing matches after removing it. The file is replaced atomically, and only
if it did not change between reading and writing (the dispatcher removes lines when it starts jobs).
"""
import re
import sys
import time
from pathlib import Path

p, line, pat = Path(sys.argv[1]), sys.argv[2], re.compile(sys.argv[3])
for _ in range(5):
    text = p.read_text()
    rows = [l for l in text.splitlines() if l.strip()]
    if line not in rows:
        print("line not in the list"); break
    rest = [l for l in rows if l != line]
    i = next((k for k, l in enumerate(rest) if pat.search(l)), None)
    if i is None or rows.index(line) == i:
        print("nothing to move"); break
    tmp = p.with_name(p.name + ".move")
    tmp.write_text("\n".join(rest[:i] + [line] + rest[i:]) + "\n")
    if p.read_text() == text:
        tmp.replace(p); print(f"moved to position {i}"); break
    tmp.unlink(); time.sleep(0.5)
