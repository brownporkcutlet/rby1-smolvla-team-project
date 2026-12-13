"""Queue order of plan 52-12 (2026-12-12 04:14): F5 rest -> F10 r2 (10) -> F12 r1 (10, runnable when trained) -> F10 r3 (10)
-> baseline r3 T5, T6 -> F7 stage 1 -> combo r3, F1b (kept at the very end so a lane never idles).
Parked (written to eval_jobs.parked_52-12.txt, not run): F3 repeat, F4/F6/F8/F9/F11 remaining tasks. CAS + atomic replace."""
import sys
from pathlib import Path
p = Path(sys.argv[1]); old = p.read_text()
rows = [l for l in old.splitlines() if l.strip()]
def take(pred):
    got = [l for l in rows if pred(l)]
    for l in got: rows.remove(l)
    return got
ORDER = "T2 T3 T10 T9 T1 T7 T4 T5 T6 T8".split()
new = take(lambda l: l.startswith("eval_f5_r1 "))
for tag in ("eval_f10_r2", "eval_f12_r1", "eval_f10_r3"):
    take(lambda l: l.startswith(tag + " ")); new += [f"{tag} {t}" for t in ORDER]
new += take(lambda l: l.startswith("eval_baseline_r3 "))
new += take(lambda l: l.startswith("eval_f7_r1 "))
new += take(lambda l: l.startswith("eval_combo_r3 ") or l.startswith("eval_f1b_r1 "))
parked = rows
out = Path(sys.argv[2]) if len(sys.argv) > 2 else p
if out == p:
    if p.read_text() != old: sys.exit("queue changed while reordering: run again")
    p.with_name("eval_jobs.parked_52-12.txt").write_text("\n".join(parked) + "\n")
    tmp = p.with_name(p.name + ".order"); tmp.write_text("\n".join(new) + "\n"); tmp.replace(p)
else:
    out.write_text("\n".join(new) + "\n")
print(len(old.splitlines()), "->", len(new), "lines; parked", len(parked), ":", sorted({l.split()[0] for l in parked}))
