"""T10 can-grasp tolerance probe: run only the grasp phase (approach, descend, close, lift) of both cans with the
grasp point shifted from the can centre, for either closing direction, and see whether each can is lifted.

  cd ~/lightwheel_rby1_transfer && ./run_python.sh ~/vla_lab_runs/scripts/t10_grasp_probe.py \
      --cells "x,0,0;y,0,0;x,0.015,0;y,0,0.03" --out ~/datasets/vla_lab_exp/T10_grasp_probe/map1

A cell is "axis,dx,dy[,depth]" (depth = TCP below the can top, default 0.03 as in plan_T10): closing direction (x = TA oracle, y = turned 90 deg) and the shift of the commanded grasp
point in metres (robot frame, x forward, y left). Same simulator environment and oracle primitives as
collect_oracle.py (the motion is grasp_top() of oracle.py with the shifted point; nothing in the repo is modified by
this script); no cameras, nothing is recorded as a demonstration. One simulator process, cells in sequence. In a cell
the left hand takes the soup can, keeps it in the air, then the right hand takes the tomato sauce.
Per cell: <out>/<axis>_dx<..>_dy<..>.npz (per-step record) and one line in <out>/summary.jsonl.
"""
import argparse, json, sys, time
from pathlib import Path

REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "vla_lab/scripts"))
sys.path.insert(0, str(REPO / "scripts"))
import project_paths as paths

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cells", required=True, help='"axis,dx,dy;axis,dx,dy;..."')
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-steps", type=int, default=420)
p.add_argument("--task", default="T10", choices=["T10", "T3"], help="T3: the ketchup bottle (left hand), hand orientation as in plan_T3; 'axis' is ignored")
a = p.parse_args()
cells = [(c.split(",")[0].strip(), float(c.split(",")[1]), float(c.split(",")[2]), float(c.split(",")[3]) if len(c.split(",")) > 3 else 0.03) for c in a.cells.split(";") if c.strip()]
out = a.out.expanduser().resolve()
out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import sim_env
import oracle as om
from oracle import Oracle, UP

CANS = [("left", "alphabet_soup"), ("right", "tomato_sauce")] if a.task == "T10" else [("left", "ketchup")]
HOLD = 15
env = sim_env.TaskEnv(app, a.task, joint_speed=0.8, front_video_size=None)
names = list(env.names)
FING = {s: (names.index(f"gripper_finger_{s[0]}1"), names.index(f"gripper_finger_{s[0]}2")) for s in ("left", "right")}
cell = {}


def probe_plan(o):
    """plan_T10 up to the lift of each can, with the grasp point shifted by (dx, dy)."""
    close = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0]}[cell["axis"]]
    for side, obj in CANS:
        basket = o.env.object_center("basket")
        c = o.env.object_center(obj)
        if a.task == "T3":      # plan_T3: fingers close across the bottle's narrow side, hand turned away from the basket if needed
            _, Rk = o.env.object_pose(o.env.success_key(obj))
            narrow = Rk[:, 1] if om.size_of(o, obj)[1] < om.size_of(o, obj)[0] else Rk[:, 0]
            R = om.vertical_mount_clear(o, side, np.r_[narrow[:2], 0.0], c, basket, om.size_of(o, "basket")[:2].max() / 2 + 0.01)
        else:
            R = om.vertical(o, side, close)
        g = np.array([c[0] + cell["dx"], c[1] + cell["dy"], c[3] - cell["depth"]])   # grasp_top(depth=0.03 in plan_T10), shifted
        lift_to = basket[3] + om.size_of(o, obj)[2] + 0.06
        yield from o.move(side, g + 0.10 * UP, R, stage=f"{obj}:approach")
        yield from o.move(side, g, R, speed=0.06, tol=0.005, settle=1.5, stage=f"{obj}:pregrasp")
        yield from o.grip(side, True, 1.2, stage=f"{obj}:grasp")
        yield from o.move(side, np.array([g[0], g[1], lift_to]), R, speed=0.08, stage=f"{obj}:lift")
        o.stage = f"{obj}:hold"
        for _ in range(HOLD):
            yield


om.PLANS[a.task] = probe_plan
for axis, dx, dy, depth in cells:
    cell.update(axis=axis, dx=dx, dy=dy, depth=depth)
    env.reset(a.seed)
    o = Oracle(env)
    c0 = {obj: env.object_center(obj).copy() for _, obj in CANS}
    rows, stages, contacts, t0 = [], [], {}, time.monotonic()
    for step in range(a.max_steps):
        env.success.update()
        q = env.get_q()
        env.fk(q)
        goals = o.step()
        if o.done:
            break
        act = env.action(q, goals)
        cc = [env.object_center(obj) for _, obj in CANS]
        cc = cc + [np.zeros(4)] * (2 - len(cc))
        rows.append([step, *env.tcp("left")[0], *o.desired["left"][0], *env.tcp("right")[0], *o.desired["right"][0],
                     *cc[0][:3], *cc[1][:3],
                     float(np.clip(((q[FING["left"][1]] - q[FING["left"][0]]) / 2) / 0.045, 0, 1)),
                     float(np.clip(((q[FING["right"][1]] - q[FING["right"][0]]) / 2) / 0.045, 0, 1))])
        stages.append(o.stage)
        env.apply(act)
        for pair, imp in env.self_contact.items():
            if tuple(pair) not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                contacts["|".join(pair)] = contacts.get("|".join(pair), 0) + 1
    arr = np.array(rows, dtype=float); stages = np.array(stages)
    np.savez_compressed(out / (f"{axis}_dx{dx:+.3f}_dy{dy:+.3f}" + ("" if depth == 0.03 else f"_depth{depth:.3f}") + ".npz"), data=arr, stages=stages,
                        columns=np.array(["step", "tcpL_xyz(3)", "desL_xyz(3)", "tcpR_xyz(3)", "desR_xyz(3)", "soup_xyz(3)", "tomato_xyz(3)", "openL", "openR"]))
    s = {"axis": axis, "dx": dx, "dy": dy, "depth": depth, "seed": a.seed, "steps": len(arr), "finished": bool(o.done), "wall_s": round(time.monotonic() - t0, 1),
         "self_contacts": contacts, "log": [list(x) for x in o.log]}
    for k, (side, obj) in enumerate(CANS):
        col = 13 + 3 * k
        m_pre = stages == f"{obj}:pregrasp"; m_hold = stages == f"{obj}:hold"; m_grasp = stages == f"{obj}:grasp"
        r = {"reached": bool(m_hold.any())}
        if m_pre.any():
            i = int(np.flatnonzero(m_pre)[-1])
            tc = 1 + 6 * k
            r.update(pushed_before_close_cm=round(100 * float(np.linalg.norm(arr[i, col:col + 2] - c0[obj][:2])), 2),
                     tcp_minus_target_at_close_cm=[round(100 * float(arr[i, tc + j] - arr[i, tc + 3 + j]), 2) for j in range(3)])
        if m_grasp.any():
            j = int(np.flatnonzero(m_grasp)[-1])
            r.update(opening_after_close=round(float(arr[j, 19 + k]), 3))
        if m_hold.any():
            z = arr[m_hold, col + 2]
            r.update(rise_cm=round(100 * float(z[-1] - c0[obj][2]), 2), rise_min_hold_cm=round(100 * float(z.min() - c0[obj][2]), 2),
                     lifted=bool(z.min() - c0[obj][2] >= 0.03), opening_hold=round(float(arr[m_hold, 19 + k][-1]), 3))
        else:
            r.update(lifted=False)
        s[obj] = r
    with (out / "summary.jsonl").open("a") as f:
        f.write(json.dumps(s) + "\n")
    print("PROBE", json.dumps({k: v for k, v in s.items() if k != "log"}), flush=True)
app.close()
