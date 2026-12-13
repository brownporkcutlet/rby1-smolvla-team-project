"""Collect every finished evaluation into one table (csv + json + markdown). Read-only on the originals; re-run any time.

  nice -n 19 python ~/vla_lab_runs/submission/build_results.py

Output: ~/vla_lab_runs/submission/results/{results_long.csv, results.json, results_summary.md}
"""
import csv, json, re, statistics as st, sys
from pathlib import Path
import numpy as np

RUNS = Path.home() / "vla_lab_runs"; LOGS = RUNS / "logs"; OUT = RUNS / "submission/results"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path.home() / "lightwheel_rby1_transfer/vla_lab/scripts"))
import failure_analysis as fa

TASKS = [f"T{i}" for i in range(1, 11)]
STAGES = ["approach", "grasp", "transport", "place", "timeout"]
COND = {   # condition: (tag prefix, model folder, train log, what changed, demonstrations, inference setting)
    "baseline":  ("eval_baseline", "smolvla_t1_t10", "train_baseline.log", "TA oracle demonstrations, nothing changed", 500, "n_action_steps 50"),
    "n10":       ("eval_n10", "smolvla_t1_t10", "train_baseline.log", "H1: baseline model, inference n_action_steps 50 -> 10", 500, "n_action_steps 10"),
    "t4pull20":  ("eval_t4pull20", "smolvla_t4pull20", "train_t4pull20.log", "H2: T4 demonstrations pull the drawer 0.20 m instead of 0.14 m", 500, "n_action_steps 50"),
    "t7grasp55": ("eval_t7grasp55", "smolvla_t7grasp55", "train_t7grasp55.log", "H3: T7 demonstrations grasp the handle 5.5 cm to the side (pull 0.200 m, joint-space return)", 500, "n_action_steps 50"),
    "t3x100":    ("eval_t3x100", "smolvla_t3x100", "train_t3x100.log", "H5: T3 demonstrations 50 -> 100 (550 in total)", 550, "n_action_steps 50"),
    "combo":     ("eval_combo", "smolvla_t4pull20_t7grasp55", "train_t4pull20_t7grasp55.log", "H2 + H3 in one model (final model)", 500, "n_action_steps 50"),
    "demo700":   ("eval_demo700", "smolvla_demo700", "train_demo700.log", "final model's data + 50 more demonstrations each for T2, T3, T9, T10 (700 in total); stage 1 only (4 tasks)", 700, "n_action_steps 50"),
    "f2vlm":     ("eval_f2vlm", "smolvla_f2vlm", "train_f2vlm.log", "F2: final model's data, VLM trained too (train_expert_only=false)", 500, "n_action_steps 50"),
    "f1fk":      ("eval_f1fk", "smolvla_f1fk", "train_f1fk.log", "F1: final model's data, loss + 15.369 x hand-position term", 500, "n_action_steps 50"),
    "f3":        ("eval_f3", "smolvla_f3", "train_f3.log", "F3: F2 + F1", 500, "n_action_steps 50"),
    "f1b":       ("eval_f1b", "smolvla_f1b", "train_f1b.log", "F1b: F1 with the hand-position weight x4 (61.476)", 500, "n_action_steps 50"),
    "f4":        ("eval_f4", "smolvla_f4", "train_f4.log", "F4: F3 setting on 700 demonstrations (T2, T3, T9, T10: 100 each)", 700, "n_action_steps 50"),
    "f5":        ("eval_f5", "smolvla_f5", "train_f5.log", "F5: F3 with the training amount doubled (50,000 steps, LR schedule stretched)", 500, "n_action_steps 50"),
    "f7":        ("eval_f7", "smolvla_f7", "train_f7.log", "F7: F3 setting on the M3 demonstrations (T1, T2, T5 replaced)", 500, "n_action_steps 50"),
    "f6":        ("eval_f6", "smolvla_f6", "train_f6.log", "F6: F3 setting on 700 demonstrations, 50,000 steps", 700, "n_action_steps 50"),
    "m3":        ("eval_m3", "smolvla_m3", "train_m3.log", "M3: final model's data with T1 (H8), T2 (6 mm bite), T5 (one-finger push) demonstrations replaced", 500, "n_action_steps 50"),
}
TRAIN_NOTE = {"baseline": "alone", "n10": "(same model as baseline)", "t4pull20": "together with evaluations and a collection", "t7grasp55": "together with evaluations",
              "t3x100": "together with evaluations", "combo": "together with evaluations, collections and probes", "demo700": "alone, then with one evaluation", "f2vlm": "with one evaluation", "f1fk": "with one evaluation / oracle tests",
              "f3": "with one probe / evaluation", "f1b": "with one evaluation", "m3": "with one evaluation", "f4": "with one evaluation and a collection", "f5": "with one evaluation", "f7": "with one evaluation", "f6": "with one evaluation"}


def train_info(log, model):
    p = LOGS / log; out = {"checkpoint": f"~/vla_lab_runs/{model}/checkpoints/last/pretrained_model"}
    if not p.exists():
        return out
    t = p.read_text(errors="ignore")
    m = re.search(r"VRAM_MONITOR child pid (\d+)", t); v = re.findall(r"^VRAM (\{.*\})", t, re.M)
    if v:
        d = json.loads(v[-1].replace("'", '"'))
        out["train_peak_all_gpu_processes_mib"] = d.get("peak_total_mib")
        per = d.get("peak_mib_per_pid", {})
        if m and m.group(1) in per:
            out["train_process_peak_mib"] = per[m.group(1)]
        elif per:
            out["train_process_peak_mib"] = max(per.values()) if len(per) == 1 else None
    pk = re.findall(r"^PEAK torch reserved ([\d.]+) GB", t, re.M)
    if pk: out["train_torch_reserved_gb"] = float(pk[-1])
    ls = re.findall(r"loss:([\d.]+)", t)
    if ls: out["final_loss"] = float(ls[-1])
    return out


def train_minutes():
    out = {}
    t = (LOGS / "baseline_pipeline.log").read_text(errors="ignore")
    for key, pat in (("baseline", r"\[after\] D training done in (\d+) min"), ("t4pull20", r"\[H2\] 5\. training done in (\d+) min"), ("t7grasp55", r"\[H3\] training done in (\d+) min"),
                     ("combo", r"\[combo\] training done in (\d+) min"), ("t3x100", r"\[t3x100\] training done in (\d+) min"),
                     ("demo700", r"\[demo700\] training done in (\d+) min"), ("f2vlm", r"\[f2vlm\] training done in (\d+) min"),
                     ("f1fk", r"\[f1fk\] training done in (\d+) min"), ("f3", r"\[f3\] training done in (\d+) min"),
                     ("f1b", r"\[f1b\] training done in (\d+) min"), ("m3", r"\[m3\] training done in (\d+) min")):
        m = re.search(pat, t)
        if m: out[key] = int(m.group(1))
    out["n10"] = out.get("baseline")
    return out


def eval_vram(tag):
    """Peak nvidia-smi memory of one evaluation process and of all GPU processes together (per-task monitor logs;
    for the first evaluations, the monitor log of the whole run)."""
    own = tot = 0
    for f in sorted((RUNS / "vram").glob(f"{tag}_T*.csv")):
        pidf = f.with_suffix(".pid"); pid = pidf.read_text().strip() if pidf.exists() else ""
        for r in csv.DictReader(f.open()):
            tot = max(tot, int(r["total_mib"]))
            for item in r["processes"].split():
                pp, m = item.split(":")
                if pp == pid: own = max(own, int(m))
    if own:
        return {"eval_process_peak_mib": own, "eval_all_gpu_processes_peak_mib": tot}
    if tag != "eval_baseline_r1":     # e.g. eval_n10_r1: its whole-run monitor also saw trainings, so no per-process value
        return {"eval_vram_note": "no per-task monitor (other GPU jobs ran at the same time)"}
    old = [RUNS / "vram_eval_baseline.csv", RUNS / "vram_eval_baseline_C.csv"]
    for f in old:      # whole-run monitor: the largest single process seen (every GPU process in that period was an evaluation or the monitor's child)
        if f.exists():
            for r in csv.DictReader(f.open()):
                tot = max(tot, int(r["total_mib"]))
                for item in r["processes"].split():
                    own = max(own, int(item.split(":")[1]))
    return {"eval_process_peak_mib": own, "eval_all_gpu_processes_peak_mib": tot, "eval_vram_source": "whole-run monitor"} if own else {}


def one_task(tag, T):
    d = RUNS / tag / T
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text()); stages = dict.fromkeys(STAGES, 0); n = 0
    for f in sorted(d.glob("episode_seed*.npz")):
        z = np.load(f); n += 1
        if not bool(z["success"]):
            tr = [json.loads(x) for x in z["trace"]]; marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
            stages[fa.classify(T, tr, marks)[0] if tr else "approach"] += 1
    return {"successes": s["successes"], "episodes": s["episodes"], "self_contact_episodes": s.get("episodes_with_self_contact"), "failure_stages": stages, "episode_files": n}


tm = train_minutes(); res = {"conditions": {}, "generated": __import__("datetime").datetime.now().strftime("%F %T")}
rows = []
for c, (prefix, model, log, what, demos, infer) in COND.items():
    tags = sorted([p.name for p in RUNS.glob(prefix + "_r*") if re.fullmatch(prefix + r"_r\d+", p.name)], key=lambda s: int(s.rsplit("_r", 1)[1]))
    info = {"change": what, "demonstrations": demos, "inference": infer, "model": model, "training_minutes": tm.get(c), "training_ran": TRAIN_NOTE[c], **train_info(log, model), "rounds": {}}
    for tag in tags:
        r = {"tasks": {}, **eval_vram(tag)}
        for T in TASKS:
            o = one_task(tag, T)
            if o:
                r["tasks"][T] = o
                rows.append([c, tag, tag.rsplit("_r", 1)[1], T, o["successes"], o["episodes"]] + [o["failure_stages"][k] for k in STAGES])
        r["complete"] = len(r["tasks"]) == 10
        if r["complete"]:
            r["total"] = sum(v["successes"] for v in r["tasks"].values()); r["macro_percent"] = round(100 * r["total"] / 500, 1)
        info["rounds"][tag] = r
    # mean and sd over rounds
    agg = {}
    for T in TASKS:
        v = [r["tasks"][T]["successes"] for r in info["rounds"].values() if T in r["tasks"]]
        if v: agg[T] = {"n_rounds": len(v), "values": v, "mean": round(st.mean(v), 2), "sd": round(st.stdev(v), 2) if len(v) > 1 else None}
    full = [r["total"] for r in info["rounds"].values() if r.get("complete")]
    info["per_task"] = agg
    info["complete_rounds"] = {"n": len(full), "totals": full, "mean_percent": round(100 * st.mean(full) / 500, 2) if full else None, "sd_percent": round(100 * st.stdev(full) / 500, 2) if len(full) > 1 else None}
    res["conditions"][c] = info
(OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
with (OUT / "results_long.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["condition", "evaluation", "round", "task", "successes", "episodes"] + ["fail_" + k for k in STAGES]); w.writerows(rows)

L = [f"# Evaluation results (generated {res['generated']})", "", "50 public seeds (100000-100049) per task, success_original, horizons from eval_horizons.json, checkpoints/last.", ""]
L += ["## Conditions", "", "| condition | change | demonstrations | training (min) | training ran | training process peak VRAM (MiB) | evaluation process peak VRAM (MiB) | final loss | complete rounds: mean ± sd (%) |", "|---|---|---|---|---|---|---|---|---|"]
for c, i in res["conditions"].items():
    ev = [r.get("eval_process_peak_mib") for r in i["rounds"].values() if r.get("eval_process_peak_mib")]
    cr = i["complete_rounds"]
    ms = "-" if not cr["n"] else (f"{cr['mean_percent']:.1f}" + (f" ± {cr['sd_percent']:.1f}" if cr["sd_percent"] is not None else " (1 round)") + f" [{', '.join(str(t) for t in cr['totals'])} of 500]")
    L.append(f"| {c} | {i['change']} | {i['demonstrations']} | {i['training_minutes']} | {i['training_ran']} | {i.get('train_process_peak_mib', '-')} | {max(ev) if ev else '-'} | {i.get('final_loss', '-')} | {ms} |")
L += ["", "## Successes per task and round (of 50)", "", "| condition | evaluation | " + " | ".join(TASKS) + " | total | % |", "|---|---|" + "---|" * 12]
for c, i in res["conditions"].items():
    for tag, r in i["rounds"].items():
        L.append(f"| {c} | {tag} | " + " | ".join(str(r["tasks"][T]["successes"]) if T in r["tasks"] else "" for T in TASKS) + f" | {r.get('total', '')} | {r.get('macro_percent', '')} |")
    if len(i["rounds"]) > 1:
        L.append(f"| {c} | mean ± sd | " + " | ".join((f"{i['per_task'][T]['mean']:.1f}" + (f" ± {i['per_task'][T]['sd']:.1f}" if i['per_task'][T]['sd'] is not None else "")) if T in i["per_task"] else "" for T in TASKS) + " | | |")
L += ["", "## Failure stages per round (approach / grasp / transport / place / timeout)", "", "| condition | evaluation | " + " | ".join(TASKS) + " | all |", "|---|---|" + "---|" * 11]
for c, i in res["conditions"].items():
    for tag, r in i["rounds"].items():
        tot = [sum(r["tasks"][T]["failure_stages"][k] for T in r["tasks"]) for k in STAGES]
        L.append(f"| {c} | {tag} | " + " | ".join("/".join(str(r["tasks"][T]["failure_stages"][k]) for k in STAGES) if T in r["tasks"] else "" for T in TASKS) + " | " + "/".join(map(str, tot)) + (" (partial)" if not r.get("complete") else "") + " |")
(OUT / "results_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
