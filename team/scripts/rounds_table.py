"""Repeat-evaluation table of one model:  python rounds_table.py f12 [rounds...]      (default rounds 1 2 3)
Per task: successes of each round (50 episodes, public seeds 100000..100049) and their mean. Per round: total of 500 and success rate.
Mean and standard deviation (sample, n-1) of the round success rates; rounds that are not complete are listed as incomplete and left out.
Also prints each complete round's failure table (logs/eval_<name>_r<k>_failure_analysis.table.md) when it exists.
"""
import json, statistics as st, sys
from pathlib import Path
RUNS = Path.home() / "vla_lab_runs"; TASKS = [f"T{i}" for i in range(1, 11)]
name = sys.argv[1]; rounds = [int(x) for x in sys.argv[2:]] or [1, 2, 3]
S = {}
for k in rounds:
    for t in TASKS:
        f = RUNS / f"eval_{name}_r{k}" / t / "summary.json"
        if f.exists():
            d = json.loads(f.read_text()); assert d["episodes"] == 50, (k, t, d["episodes"]); S[(k, t)] = d["successes"]
full = [k for k in rounds if all((k, t) in S for t in TASKS)]
print(f"# {name.upper()}: 반복 평가 (공개 seed 100000~100049, task 당 50회)\n")
print("| task | " + " | ".join(f"{k}회차" for k in rounds) + " | 평균 (끝난 회차) |\n|---|" + "---|" * (len(rounds) + 1))
for t in TASKS:
    v = [S.get((k, t)) for k in rounds]; w = [x for x in v if x is not None]
    print(f"| {t} | " + " | ".join("-" if x is None else str(x) for x in v) + f" | {st.mean(w):.1f} |" if w else f"| {t} | " + " | ".join("-" for _ in v) + " | - |")
tot = {k: sum(S[(k, t)] for t in TASKS) for k in full}
print("| 합계 (500회 중) | " + " | ".join(str(tot[k]) if k in tot else f"({sum(S.get((k, t), 0) for t in TASKS)}, {sum((k, t) in S for t in TASKS)}개 task)" for k in rounds)
      + (f" | {st.mean(tot.values()):.1f} |" if tot else " | - |"))
if tot:
    r = [100 * tot[k] / 500 for k in full]
    print(f"\n끝난 회차 {full}: 성공률 " + ", ".join(f"{x:.1f}%" for x in r)
          + (f" → **평균 {st.mean(r):.1f}% ± {st.stdev(r):.1f}%p** (회차 사이 표준편차, n = {len(r)}, n−1 로 나눔)" if len(r) > 1 else " (회차 1개: 표준편차 없음)"))
    for k in full:
        m = [100 * S[(k, t)] / 50 for t in TASKS]
        print(f"- {k}회차: task 별 성공률의 평균 ± 표준편차 (task 사이) {st.mean(m):.1f} ± {st.stdev(m):.1f}%")
for k in full:
    f = RUNS / "logs" / f"eval_{name}_r{k}_failure_analysis.table.md"
    if f.exists(): print(f"\n## {k}회차 실패 분류\n\n" + f.read_text().strip())
