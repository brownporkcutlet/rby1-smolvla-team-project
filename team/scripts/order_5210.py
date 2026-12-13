"""Queue order of plan 52-10 (2026-12-11 07:30): F4 T1 -> F10 ten tasks -> F11 T9 -> F6 stage 1 -> F5 rest -> F7 stage 1 -> F3 repeat
-> F4 rest, third rounds, F1b -> F8 rest. Keeps every existing line (only reorders), adds F10's ten lines and F11's T9 line.
Compare-and-swap on the file content; atomic replace."""
import sys
from pathlib import Path
p = Path(sys.argv[1])
old = p.read_text()
rows = [l for l in old.splitlines() if l.strip()]
def take(pred):
    got = [l for l in rows if pred(l)]
    for l in got: rows.remove(l)
    return got
new = []
new += take(lambda l: l in ("eval_f4_r1 T7", "eval_f4_r1 T1"))
take(lambda l: l.startswith("eval_f10_r1 ") or l == "eval_f11_r1 T9")
new += [f"eval_f10_r1 {t}" for t in "T2 T3 T10 T9 T1 T7 T4 T5 T6 T8".split()]
new += ["eval_f11_r1 T9"]
new += take(lambda l: l.startswith("eval_f6_r1 "))
new += take(lambda l: l.startswith("eval_f5_r1 "))
new += take(lambda l: l.startswith("eval_f7_r1 "))
new += take(lambda l: l.startswith("eval_f3_r3 "))
f8 = take(lambda l: l.startswith("eval_f8_r1 "))
new += rows + f8
out = Path(sys.argv[2]) if len(sys.argv) > 2 else p
if out == p:
    if p.read_text() != old: sys.exit("queue changed while reordering: run again")
    tmp = p.with_name(p.name + ".order"); tmp.write_text("\n".join(new) + "\n"); tmp.replace(p)
else:
    out.write_text("\n".join(new) + "\n")
print(len(old.splitlines()), "->", len(new), "lines")
