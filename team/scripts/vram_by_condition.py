"""Peak GPU memory of one evaluation condition, from the per-task vram_monitor logs written by eval_jobs.sh.

  python vram_by_condition.py <tag>      e.g. eval_t4pull20_r1
For each task: the peak of that task's own evaluation process, and the peak of the sum over all GPU processes
while it ran (other jobs included). Tasks evaluated before eval_jobs.sh existed have no per-task log.
"""
import csv, glob, os, sys
tag = sys.argv[1]
root = os.path.expanduser("~/vla_lab_runs/vram")
rows = []
for f in sorted(glob.glob(f"{root}/{tag}_T*.csv")):
    task = os.path.basename(f)[len(tag) + 1:-4]
    pidf = f[:-4] + ".pid"
    pid = open(pidf).read().strip() if os.path.exists(pidf) else ""
    own = tot = 0
    for r in csv.DictReader(open(f)):
        tot = max(tot, int(r["total_mib"]))
        for item in r["processes"].split():
            p, m = item.split(":")
            if p == pid:
                own = max(own, int(m))
    rows.append((task, pid, own, tot))
if rows:
    print(f"{tag}: peak of one evaluation process {max(r[2] for r in rows)} MiB; peak of all GPU processes together {max(r[3] for r in rows)} MiB ({len(rows)} tasks with a per-task log)")
    for task, pid, own, tot in sorted(rows, key=lambda r: int(r[0][1:])):
        print(f"  {task}: own process {own} MiB (pid {pid or 'unknown'}), all GPU processes {tot} MiB")
else:
    print(f"{tag}: no per-task VRAM logs")
old = os.path.expanduser(f"~/vla_lab_runs/vram_{tag}.csv")
if os.path.exists(old):
    tot = 0; per = {}
    for r in csv.DictReader(open(old)):
        tot = max(tot, int(r["total_mib"]))
        for item in r["processes"].split():
            p, m = item.split(":"); per[p] = max(per.get(p, 0), int(m))
    print(f"  earlier log {os.path.basename(old)}: peak of all GPU processes {tot} MiB; largest single processes {sorted(per.values(), reverse=True)[:4]} MiB (training / collection processes included)")
