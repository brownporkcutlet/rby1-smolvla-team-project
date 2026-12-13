"""T7 handle-grasp tolerance probe: run only the drawer phase of the oracle with a grasp offset and log every step.

  cd ~/lightwheel_rby1_transfer && PYTHONPATH=vla_lab/scripts ./run_python.sh ~/vla_lab_runs/scripts/t7_grasp_probe.py \
      --cells "0,0;0.015,0" --out ~/datasets/vla_lab_exp/T7_grasp_probe/row1

Uses the same simulator environment and oracle code as collect_oracle.py (nothing in the repo is modified by this
script); no cameras are rendered and nothing is recorded as a demonstration. One simulator process, cells in sequence.
Per cell it writes <out>/dy<..>_dz<..>.npz: per-step commanded and actual left TCP, drawer joint, measured gripper
opening, gripper command, oracle stage; plus a one-line summary in <out>/summary.jsonl.
"""
import argparse, json, os, sys, time
from pathlib import Path

REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "vla_lab/scripts"))
sys.path.insert(0, str(REPO / "scripts"))
import project_paths as paths

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cells", required=True, help='"dy,dz;dy,dz;..." in metres')
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-steps", type=int, default=330)
a = p.parse_args()
cells = [tuple(float(v) for v in c.split(",")) for c in a.cells.split(";") if c.strip()]
out = a.out.expanduser().resolve()
out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import sim_env
import oracle as oracle_mod
from oracle import Oracle

J = "StorageFurniture136_Drawer001_joint"
env = sim_env.TaskEnv(app, "T7", joint_speed=0.8, front_video_size=None)
names = list(env.names)
fl = (names.index("gripper_finger_l1"), names.index("gripper_finger_l2"))


def drawer():
    for k in env.success.arts:
        j = env.fixture_joints(k)
        if J in j:
            return float(j[J])
    return float("nan")


for dy, dz in cells:
    oracle_mod.T7_GRASP_DY, oracle_mod.T7_GRASP_DZ = dy, dz
    env.reset(a.seed)
    handle0 = env.handle_point("Drawer001").copy()
    o = Oracle(env)
    rows, contacts, t0 = [], {}, time.monotonic()
    for step in range(a.max_steps):
        env.success.update()
        q = env.get_q()
        env.fk(q)
        goals = o.step()
        if not o.stage.startswith("drawer") and o.stage != "start":
            break
        act = env.action(q, goals)
        rows.append((step, o.stage, *env.tcp("left")[0], *o.desired["left"][0], drawer(),
                     float(np.clip(((q[fl[1]] - q[fl[0]]) / 2) / 0.045, 0, 1)), float(env.grip_open["left"])))
        env.apply(act)
        for pair, imp in env.self_contact.items():
            if tuple(pair) not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                contacts["|".join(pair)] = contacts.get("|".join(pair), 0) + 1
    stages = [r[1] for r in rows]
    arr = np.array([[r[0], *r[2:]] for r in rows], dtype=float)   # step, tcp xyz, desired xyz, q, opening, grip_open
    np.savez_compressed(out / f"dy{dy:+.3f}_dz{dz:+.3f}.npz", data=arr, stages=np.array(stages), handle0=handle0,
                        columns=np.array(["step", "tcp_x", "tcp_y", "tcp_z", "des_x", "des_y", "des_z", "drawer", "opening", "grip_open"]))
    qd, op, go = arr[:, 7], arr[:, 8], arr[:, 9]
    close = [i for i in range(1, len(go)) if go[i] < 0.5 <= go[i - 1]]
    rel = [i for i in range(1, len(go)) if go[i] >= 0.5 > go[i - 1]]
    ic = close[0] if close else None
    ir = rel[0] if rel else len(arr) - 1
    s = {"dy": dy, "dz": dz, "steps": len(arr), "wall_s": round(time.monotonic() - t0, 1), "handle0": handle0.round(4).tolist(),
         "self_contacts": contacts, "log": [list(x) for x in o.log]}
    if ic is not None:
        mv = np.flatnonzero(qd > 0.003)
        m0 = int(mv[0]) if len(mv) else ic
        ref = min(m0, ir)
        off = (arr[:, 1] - arr[ref, 1]) + (qd - qd[ref])
        slip = [t for t in range(ref, ir) if off[t] < -0.010]
        s.update(close_step=ic, release_step=ir,
                 err_actual=[round(float(arr[ic, 1 + k] - handle0[k]), 4) for k in range(3)],
                 err_commanded=[round(float(arr[ic, 4 + k] - handle0[k]), 4) for k in range(3)],
                 target_minus_actual_settled=[round(float(arr[min(ic + 15, ir - 1), 4 + k] - arr[min(ic + 15, ir - 1), 1 + k]), 4) for k in range(3)],
                 opening_settled=round(float(op[min(ic + 15, ir - 1)]), 3), opening_min_hold=round(float(op[ic:ir].min()), 3),
                 q_at_release=round(float(qd[ir]), 4), q_max=round(float(qd.max()), 4), q_final=round(float(qd[-1]), 4),
                 hand_travel_x=round(float(arr[ic, 1] - arr[ir, 1]), 4),
                 joint_per_hand=round(float((qd[ir] - qd[ref]) / max(arr[ref, 1] - arr[ir, 1], 1e-6)), 3),
                 slip_step=(slip[0] if slip else None), q_at_slip=(round(float(qd[slip[0]]), 4) if slip else None),
                 holds=bool(qd[ir] >= 0.15))
    with (out / "summary.jsonl").open("a") as f:
        f.write(json.dumps(s) + "\n")
    print("PROBE", json.dumps({k: v for k, v in s.items() if k != "log"}), flush=True)
app.close()
