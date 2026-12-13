"""T2 rim-pinch tolerance probe: pinch the bowl's rim with a given bite depth and a shifted grasp point, lift, carry
to above the plate, and see whether the bowl is still in the hand at the end of the carry.

  cd ~/lightwheel_rby1_transfer && ./run_python.sh ~/vla_lab_runs/scripts/t2_rim_probe.py \
      --cells "0.003,0,0;0.012,0,0;0.003,-0.01,0;0.012,0,0.005" --out ~/datasets/vla_lab_exp/T2_rim_probe/map1

A cell is "depth,dx,dz": TCP depth below the bowl top (0.003 = TA oracle), shift across the rim along robot x
(negative = toward the robot, outside the bowl; positive = toward the bowl centre) and shift in height (positive = up).
Same environment and oracle primitives as collect_oracle.py (pinch_rim_plan / place_held of oracle.py up to the end of
the carry, with the shifted point); no cameras, nothing recorded as a demonstration, the repo is not modified.
"""
import argparse, json, sys, time
from pathlib import Path

REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "vla_lab/scripts")); sys.path.insert(0, str(REPO / "scripts"))
import project_paths as paths

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cells", required=True); p.add_argument("--out", type=Path, required=True)
p.add_argument("--seed", type=int, default=0); p.add_argument("--max-steps", type=int, default=400)
a = p.parse_args()
cells = [tuple(float(v) for v in c.split(",")) for c in a.cells.split(";") if c.strip()]
out = a.out.expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()

import pinocchio  # noqa: F401
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import sim_env
import oracle as om
from oracle import Oracle, UP

env = sim_env.TaskEnv(app, "T2", joint_speed=0.8, front_video_size=None)
names = list(env.names); FL = (names.index("gripper_finger_l1"), names.index("gripper_finger_l2"))
cell = {}


def probe_plan(o):
    side, obj = "left", "bowl"
    plate = o.env.object_center("plate"); bowl = o.env.object_center(obj)
    rim = om.size_of(o, obj)[0] / 2 - 0.006
    rest = np.array([plate[0], plate[1], plate[3] + (bowl[3] - bowl[2])])
    R = om.ready_R(o, side) if om.T2_HAND == "ready" else om.vertical(o, side, [1.0, 0.0, 0.0])   # ORACLE_T2_HAND (H9)
    c = o.env.object_center(obj)
    g = np.array([c[0] - rim + cell["dx"], c[1], c[3] - cell["depth"] + cell["dz"]])        # pinch_rim_plan, shifted
    yield from o.move(side, g + 0.10 * UP, R, stage="approach")
    yield from o.move(side, g, R, speed=0.06, tol=0.005, settle=1.5, stage="pregrasp")
    yield from o.grip(side, True, 1.2, stage="grasp")
    yield from o.move(side, g + 0.12 * UP, R, speed=0.08, stage="lift")
    off = o.carry_offset(side, obj)                                                         # place_held up to the carry
    drop = rest - off + 0.01 * UP
    p_now = o.desired[side][0]; z = max(p_now[2], drop[2] + 0.10)
    if z > p_now[2] + 0.005:
        yield from o.move(side, np.array([p_now[0], p_now[1], z]), R, speed=0.08, settle=0.3, stage="lift")
    yield from o.move(side, np.array([drop[0], drop[1], z]), R, stage="carry")
    o.stage = "hold"
    for _ in range(15):
        yield


om.PLANS["T2"] = probe_plan
for depth, dx, dz in cells:
    cell.update(depth=depth, dx=dx, dz=dz)
    env.reset(a.seed); o = Oracle(env)
    c0 = env.object_center("bowl").copy(); rows, stages, contacts, scene, t0 = [], [], {}, {}, time.monotonic()
    for step in range(a.max_steps):
        env.success.update(); q = env.get_q(); env.fk(q)
        goals = o.step()
        if o.done:
            break
        act = env.action(q, goals); b = env.object_center("bowl")
        rows.append([step, *env.tcp("left")[0], *o.desired["left"][0], *b[:3], float(np.clip(((q[FL[1]] - q[FL[0]]) / 2) / 0.045, 0, 1))]); stages.append(o.stage)
        env.apply(act)
        for pair in env.self_contact:
            if tuple(pair) not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                contacts["|".join(pair)] = contacts.get("|".join(pair), 0) + 1
    arr = np.array(rows); stages = np.array(stages)
    np.savez_compressed(out / f"d{depth:.3f}_dx{dx:+.3f}_dz{dz:+.3f}.npz", data=arr, stages=stages, columns=np.array(["step", "tcp(3)", "des(3)", "bowl(3)", "opening"]))
    s = {"hand": om.T2_HAND, "depth": depth, "dx": dx, "dz": dz, "seed": a.seed, "steps": len(arr), "finished": bool(o.done), "wall_s": round(time.monotonic() - t0, 1), "self_contacts": contacts, "log": [list(x) for x in o.log]}
    mp, mg, ml, mc, mh = (stages == k for k in ("pregrasp", "grasp", "lift", "carry", "hold"))
    if mp.any():
        i = int(np.flatnonzero(mp)[-1]); s.update(tcp_minus_target_at_close_cm=[round(100 * float(arr[i, 1 + j] - arr[i, 4 + j]), 2) for j in range(3)], pushed_before_close_cm=round(100 * float(np.linalg.norm(arr[i, 7:9] - c0[:2])), 2))
    if mg.any():
        s.update(opening_after_close=round(float(arr[np.flatnonzero(mg)[-1], 10]), 3))
    rise = arr[:, 9] - c0[2]
    s.update(rise_after_lift_cm=round(100 * float(rise[np.flatnonzero(ml)[-1]]), 2) if ml.any() else None,
             rise_end_of_carry_cm=round(100 * float(rise[np.flatnonzero(mc)[-1]]), 2) if mc.any() else None,
             rise_end_cm=round(100 * float(rise[-1]), 2), opening_end=round(float(arr[-1, 10]), 3))
    if mh.any():
        offs = arr[mh, 7:10] - arr[mh, 1:4]
        s.update(held_to_end=bool(rise[mh].min() >= 0.05 and np.linalg.norm(offs[-1] - offs[0]) < 0.01), bowl_minus_tcp_end_cm=[round(100 * float(v), 2) for v in offs[-1]])
    else:
        s.update(held_to_end=False)
    with (out / "summary.jsonl").open("a") as f:
        f.write(json.dumps(s) + "\n")
    print("PROBE", json.dumps({k: v for k, v in s.items() if k != "log"}), flush=True)
app.close()
