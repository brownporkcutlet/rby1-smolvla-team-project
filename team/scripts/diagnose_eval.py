"""Diagnose SmolVLA evaluation episodes (and the oracle demonstrations) with the same measurements.

  python diagnose_eval.py --eval ~/vla_lab_runs/eval_baseline_r1 [--out DIR] [--tasks "T4 T7"] [--no-demos]

Reads only (nothing in the evaluation folder or the repo is changed). Inputs:
  evaluation : <eval>/<task>/episode_seed*.npz written by vla_lab/scripts/eval_smolvla.py
               (actions [N,16]; trace = per-step TCPs, gripper openings, object centres, fixture joints; landmarks)
  demos      : ~/datasets/vla_lab/<task>/oracle_raw_meta (or oracle_raw)/episode-*/{success_state.jsonl,trajectory.npz}
Outputs in --out (default <eval>/diagnosis):
  episodes.csv         one row per evaluation episode
  demos.csv            one row per demonstration (same columns where they apply)
  summary.md           per-task tables: demonstration vs policy success vs policy failure (medians)

Conventions
  step i (0-based) is the i-th action; its position inside an action chunk is i % n_action_steps.
  A hand "closes" when its gripper command goes open(>0.5) -> closed, "opens" on the way back.
  Object lift = rise of the object's centre z after the close, until that hand opens again.
"""
import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "vla_lab/scripts"))
import failure_analysis as fa  # noqa: E402  (same stage rules as the TA tool; importing does not run it)

DATA = Path.home() / "datasets/vla_lab"
D1, D3 = "StorageFurniture136_Drawer001_joint", "StorageFurniture136_Drawer003_joint"
# task -> list of (kind, target). pick: object name in the trace; joint: (joint, need, closing, landmark)
SPEC = {
    "T1": [("pick", "bowl")], "T2": [("pick", "bowl")], "T3": [("pick", "ketchup")], "T8": [("pick", "middle_bowl")],
    "T10": [("pick", "alphabet_soup"), ("pick", "tomato_sauce")],
    "T4": [("joint", (D1, 0.5 * 0.2296, False, "handle"))],
    "T5": [("joint", ("microjoint", 0.6 * np.pi / 2, False, "handle"))],
    "T6": [("joint", ("knob_center_joint", 0.35, False, "knob"))],
    "T7": [("joint", (D1, 0.3 * 0.2296, False, "handle")), ("pick", "bowl")],
    # T9: the bowl is the first thing grasped; the later close is the closed-finger drawer push
    "T9": [("pick", "bowl", "first"), ("joint", (D3, 0.005 * 0.2296, True, "handle"))],
}
HANDS = {"right": 0, "left": 1}  # column of the [N,2] open-flag array


def switches(open_flags):
    """[(step, 'close'|'open')] for one hand from a boolean open array."""
    out = []
    for i in range(1, len(open_flags)):
        if open_flags[i] != open_flags[i - 1]:
            out.append((i, "open" if open_flags[i] else "close"))
    return out


def measure(task, tr, opened, n_chunk, marks):
    """tr: list of trace rows (dicts, robot frame). opened: [N,2] bool (right, left). Returns a flat dict."""
    row = {}
    n = len(tr)
    tcp = {h: np.array([r[f"tcp_{h}"] for r in tr]) for h in HANDS}
    sw = {h: switches(opened[:, c]) for h, c in HANDS.items()}
    row["grip_switches"] = " ".join(f"{h[0].upper()}:{k}@{i}({i % n_chunk})" for h in ("left", "right") for i, k in sw[h])
    closes = sorted((i, h) for h in HANDS for i, k in sw[h] if k == "close")
    row["n_close"] = len(closes)
    for kind, target, *opt in SPEC[task]:
        if kind == "pick":
            obj = target
            p = np.array([r.get(obj, [np.nan] * 3) for r in tr], dtype=float)
            # the close event whose hand is nearest to this object at that moment
            # (or simply the first close of the episode where the task says so)
            best = None
            for i, h in closes:
                d = float(np.linalg.norm(tcp[h][i, :2] - p[i, :2]))
                if best is None or d < best[0]:
                    best = (d, i, h)
                if opt and opt[0] == "first":
                    break
            pre = f"{obj}."
            row[pre + "lift_max_episode"] = round(float(np.nanmax(p[:, 2]) - p[0, 2]), 4)
            row[pre + "xy_shift_max"] = round(float(np.nanmax(np.linalg.norm(p[:, :2] - p[0, :2], axis=1))), 4)
            if best is None:
                row[pre + "close_step"] = ""
                continue
            d, i, h = best
            nxt = [j for j, k in sw[h] if k == "open" and j > i]
            end = nxt[0] if nxt else n
            row[pre + "hand"] = h
            row[pre + "close_step"] = i
            row[pre + "close_chunk_pos"] = i % n_chunk
            row[pre + "close_dxy"] = round(d, 4)
            row[pre + "close_dx"] = round(float(tcp[h][i, 0] - p[i, 0]), 4)
            row[pre + "close_dy"] = round(float(tcp[h][i, 1] - p[i, 1]), 4)
            row[pre + "close_dz"] = round(float(tcp[h][i, 2] - p[i, 2]), 4)
            row[pre + "lift_after_close"] = round(float(np.nanmax(p[i:end, 2]) - p[i, 2]), 4)
            row[pre + "hold_steps"] = end - i
            # closest approach of that hand to the object before closing (did it ever line up?)
            row[pre + "min_dxy_before_close"] = round(float(np.nanmin(np.linalg.norm(tcp[h][: i + 1, :2] - p[: i + 1, :2], axis=1))), 4)
        else:
            joint, need, closing, mark = target
            q = np.array([r.get(joint, np.nan) for r in tr], dtype=float)
            if np.isnan(q).all():
                continue
            q = np.where(np.isnan(q), 0.0, q)
            pre = "joint."
            ok = (q <= need) if closing else (q >= need)
            ext = float(q.min() if closing else q.max())
            i_ext = int(q.argmin() if closing else q.argmax())
            row[pre + "name"] = joint
            row[pre + "need"] = round(float(need), 4)
            row[pre + "start"] = round(float(q[0]), 4)
            row[pre + "extreme"] = round(ext, 4)
            row[pre + "extreme_step"] = i_ext
            row[pre + "final"] = round(float(q[-1]), 4)
            row[pre + "shortfall_final"] = round(float((q[-1] - need) if closing else (need - q[-1])), 4)  # > 0 means not enough
            row[pre + "shortfall_extreme"] = round(float((ext - need) if closing else (need - ext)), 4)
            row[pre + "springback"] = round(float(abs(q[-1] - ext)), 4)
            cross = int(np.argmax(ok)) if ok.any() else None
            row[pre + "cross_step"] = "" if cross is None else cross
            row[pre + "steps_ok_total"] = int(ok.sum())
            # the hand that works on the fixture = the hand nearest to the landmark when the joint starts to move
            moving = np.flatnonzero(np.abs(q - q[0]) > 0.003)
            if len(moving) and marks.get(mark) is not None:
                m0 = int(moving[0])
                lm = np.array(marks[mark], dtype=float)
                h = min(HANDS, key=lambda s: np.linalg.norm(tcp[s][m0] - lm))
                row[pre + "hand"] = h
                row[pre + "move_start_step"] = m0
                # release = that hand's first gripper-open command after the joint started to move
                rel = [j for j, k in sw[h] if k == "open" and j >= m0]
                cl = [j for j, k in sw[h] if k == "close" and j <= m0]
                if cl:
                    row[pre + "grasp_close_step"] = cl[-1]
                    row[pre + "grasp_close_chunk_pos"] = cl[-1] % n_chunk
                    row[pre + "grasp_close_dist_landmark"] = round(float(np.linalg.norm(tcp[h][cl[-1]] - lm)), 4)
                if rel:
                    r0 = rel[0]
                    row[pre + "release_step"] = r0
                    row[pre + "release_chunk_pos"] = r0 % n_chunk
                    row[pre + "q_at_release"] = round(float(q[min(r0, n - 1)]), 4)
                    row[pre + "release_minus_cross"] = "" if cross is None else r0 - cross
                    # slip: joint travel per metre of hand travel between move start and release
                    hand_travel = float(np.linalg.norm(tcp[h][min(r0, n - 1)] - tcp[h][m0]))
                    row[pre + "hand_travel"] = round(hand_travel, 4)
                    row[pre + "joint_per_hand_travel"] = round(float(abs(q[min(r0, n - 1)] - q[m0]) / hand_travel), 3) if hand_travel > 1e-3 else ""
                # hand left the (moving) grasp point: TCP more than 3 cm from where it was relative to the joint
                if not closing and "Drawer" in joint:
                    grasp_at = tcp[h][m0] - np.array([-(q[m0] - q[0]), 0.0, 0.0])
                    handle_now = grasp_at[None, :] + np.c_[-(q - q[0]), np.zeros(n), np.zeros(n)]
                    away = np.flatnonzero((np.linalg.norm(tcp[h] - handle_now, axis=1) > 0.03) & (np.arange(n) > m0))
                    if len(away):
                        row[pre + "hand_left_step"] = int(away[0])
                        row[pre + "q_when_hand_left"] = round(float(q[int(away[0])]), 4)
    return row


# ---------------------------------------------------------------- evaluation episodes
def eval_rows(root, task, n_chunk):
    d = root / task
    rows = []
    meta = {}
    if (d / "episodes.json").exists():
        meta = {e["seed"]: e for e in json.loads((d / "episodes.json").read_text())}
    for f in sorted(d.glob("episode_seed*.npz")):
        seed = int(f.stem.replace("episode_seed", ""))
        z = np.load(f)
        tr = [json.loads(x) for x in z["trace"]]
        if not tr:
            continue
        marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
        act = z["actions"]
        opened = np.c_[act[:, 14] > 0.5, act[:, 15] > 0.5]
        success = bool(z["success"])
        row = {"source": "policy", "task": task, "seed": seed, "success": int(success), "steps": len(tr)}
        if not success:
            try:
                row["stage"], row["why"] = fa.classify(task, tr, marks)
            except Exception as e:  # keep going; the measurements below do not depend on it
                row["stage"], row["why"] = "error", repr(e)
        # how sharp the gripper command is around its switches (continuous value, 0..1)
        g = act[:, 14:16]
        row["grip_cmd_ambiguous_steps"] = int(((g > 0.2) & (g < 0.8)).any(axis=1).sum())
        row.update(measure(task, tr, opened, n_chunk, marks))
        if seed in meta:
            row["self_contact_frames"] = sum(meta[seed].get("self_contact_frames", {}).values())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- demonstrations
def to_robot(p, base, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = np.array([[c, s], [-s, c]]) @ (np.asarray(p[:2]) - np.asarray(base[:2]))
    return [float(x), float(y), float(p[2] - base[2])]


def demo_rows(task, n_chunk):
    root = DATA / task / "oracle_raw"
    if not root.is_dir():
        root = DATA / task / "oracle_raw_meta"
    env = json.loads((REPO / f"environments/T{int(task[1:]):02d}.json").read_text())
    base, yaw = env["robot_base_world"], env["robot_yaw_rad"]
    keys = {o["name"]: (o.get("source_name", o["name"]), o["prim"].split("/")[-1]) for o in env["objects"]}
    seeds = {}
    att = root / "oracle_attempts.jsonl"
    if att.exists():
        for line in att.read_text().splitlines():
            a = json.loads(line)
            if a.get("raw"):
                seeds[a["raw"]] = a["seed"]
    rows = []
    for ep in sorted(p.parent for p in root.glob("episode-*/success_state.jsonl")):
        z = np.load(ep / "trajectory.npz")
        ee, cmd = z["observation.ee_pose"], z["teleop.command"]
        n = len(ee)
        opened = np.ones((n, 2), dtype=bool)
        state = {"right": True, "left": True}
        for i in range(n):
            state["right" if cmd[i, 6] > 0.5 else "left"] = bool(cmd[i, 7] > 0.5)
            opened[i] = [state["right"], state["left"]]
        tr = []
        for i, line in enumerate((ep / "success_state.jsonl").open()):
            s = json.loads(line)
            r = {"tcp_left": ee[i, 0:3].tolist(), "tcp_right": ee[i, 7:10].tolist()}
            for name, (k1, k2) in keys.items():
                src = s["rigid_objects"].get(k1) or s["rigid_objects"].get(k2) or s["articulations"].get(k1) or s["articulations"].get(k2)
                if src is not None:
                    r[name] = to_robot(src["data"]["body_com_pos_w"][0][0], base, yaw)
            for art in s["articulations"].values():
                for jn, v in zip(art["data"].get("joint_names", []), art["data"]["joint_pos"][0]):
                    r[jn] = float(v)
            tr.append(r)
        tr = tr[:n]
        # landmark stand-in for a demonstration: where the working hand was when the joint started to move
        marks = {}
        for kind, target, *_ in SPEC[task]:
            if kind == "joint":
                joint, _, _, mark = target
                q = np.array([r.get(joint, 0.0) for r in tr])
                mv = np.flatnonzero(np.abs(q - q[0]) > 0.003)
                if len(mv):
                    side = "right" if cmd[int(mv[0]), 6] > 0.5 else "left"
                    marks[mark] = tr[int(mv[0])][f"tcp_{side}"]
        row = {"source": "demo", "task": task, "seed": seeds.get(ep.name, ""), "success": 1, "steps": n}
        row.update(measure(task, tr, opened, n_chunk, marks))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- summary
def med(rows, key):
    xs = [float(r[key]) for r in rows if r.get(key, "") != "" and r.get(key) is not None and not isinstance(r.get(key), str)]
    if not xs:
        return ""
    return f"{st.median(xs):.4g} [{min(xs):.4g}..{max(xs):.4g}]"


def summarize(task, demos, pol):
    ok = [r for r in pol if r["success"]]
    bad = [r for r in pol if not r["success"]]
    keys = []
    for r in demos + pol:
        for k in r:
            if k not in keys and k not in ("source", "task", "seed", "success", "stage", "why", "grip_switches") and not k.endswith(".hand") and not k.endswith(".name"):
                keys.append(k)
    lines = [f"### {task}: policy {len(ok)}/{len(pol)} success; {len(demos)} demonstrations", ""]
    if bad:
        cnt = {}
        for r in bad:
            cnt[r.get("stage", "?")] = cnt.get(r.get("stage", "?"), 0) + 1
        lines += ["failure stages: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])), ""]
    lines += ["| measurement (median [min..max]) | demonstration | policy success | policy failure |", "|---|---|---|---|"]
    for k in keys:
        a, b, c = med(demos, k), med(ok, k), med(bad, k)
        if a or b or c:
            lines.append(f"| {k} | {a} | {b} | {c} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--tasks", default="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10")
    p.add_argument("--n-action-steps", type=int, default=50, help="chunk length used at evaluation (for chunk positions)")
    p.add_argument("--no-demos", action="store_true")
    a = p.parse_args()
    root = a.eval.expanduser().resolve()
    out = (a.out or root / "diagnosis").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    all_pol, all_demo, parts = [], [], []
    for task in a.tasks.split():
        pol = eval_rows(root, task, a.n_action_steps) if (root / task).is_dir() else []
        demos = [] if a.no_demos else demo_rows(task, a.n_action_steps)
        if not pol and not demos:
            continue
        all_pol += pol
        all_demo += demos
        parts.append(summarize(task, demos, pol))
        print(f"{task}: {len(pol)} evaluation episodes, {len(demos)} demonstrations", flush=True)
    for name, rows in (("episodes.csv", all_pol), ("demos.csv", all_demo)):
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    (out / "summary.md").write_text(f"# Diagnosis of {root}\n\n" + "\n".join(parts))
    print(f"wrote {out}/episodes.csv, demos.csv, summary.md")


if __name__ == "__main__":
    main()
