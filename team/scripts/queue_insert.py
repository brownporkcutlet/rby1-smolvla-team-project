"""Insert evaluation jobs into the dispatcher's job list by priority instead of at its head.

  python queue_insert.py <eval_jobs.txt> <before-regex> <job line> [<job line> ...]
The new lines go before the first existing line that matches <before-regex> (jobs of lower priority), or at the end of the
list when nothing matches. Lines already in the list are not added twice. The file is replaced atomically.
"""
import re
import sys
from pathlib import Path

p = Path(sys.argv[1])
pat = re.compile(sys.argv[2])
rows = [l for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
new = [l for l in sys.argv[3:] if l not in rows]
i = next((k for k, l in enumerate(rows) if pat.search(l)), len(rows))
tmp = p.with_name(p.name + ".insert")
tmp.write_text("\n".join(rows[:i] + new + rows[i:]) + "\n")
tmp.replace(p)
print(f"inserted {len(new)} job(s) at position {i} of {len(rows)}")
