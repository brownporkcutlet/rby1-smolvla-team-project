"""Small read-only helpers for the H2 (T4 pull distance) pipeline.

  python h2_tools.py compare <raw_root_A> <seed_A> <raw_root_B> <seed_B>   exit 0 if the two demonstrations match
  python h2_tools.py metrics <raw_root>                                    drawer metrics of every demonstration in a raw folder
"""
import json, statistics as st, sys
from pathlib import Path
import numpy as np

JOINT, NEED = "StorageFurniture136_Drawer001_joint", 0.5 * 0.2296


def episode_of(root, seed):
    for line in (Path(root) / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a["seed"] == int(seed) and a.get("raw"):
            return Path(root) / a["raw"], a
    raise SystemExit(f"no saved demonstration with seed {seed} in {root}")


def drawer(ep):
    q = []
    for line in (ep / "success_state.jsonl").open():
        d = json.loads(line)
        for art in d["articulations"].values():
            names = art["data"].get("joint_names", [])
            if JOINT in names:
                q.append(art["data"]["joint_pos"][0][names.index(JOINT)])
    return np.array(q)


def one(ep, att=None):
    q = drawer(ep)
    cmd = np.load(ep / "trajectory.npz")["teleop.command"]
    ok = q >= NEED
    cross = int(np.argmax(ok)) if ok.any() else None
    opened = cmd[:, 7] > 0.5
    rel = [k for k in range(1, len(opened)) if opened[k] and not opened[k - 1]]
    rel = [k for k in rel if cross is None or k >= cross - 20]
    r = {"frames": int(len(cmd)), "drawer_max": round(float(q.max()), 4), "drawer_final": round(float(q[-1]), 4),
         "cross_step": cross, "release_step": rel[0] if rel else None,
         "release_minus_cross": (rel[0] - cross) if rel and cross is not None else None,
         "final_margin": round(float(q[-1] - NEED), 4)}
    if att is not None:
        r["saved"], r["self_contacts"], r["failure_stage"] = att.get("saved"), att.get("self_contacts"), att.get("failure_stage")
    return r


if sys.argv[1] == "compare":
    (ea, _), (eb, _) = episode_of(sys.argv[2], sys.argv[3]), episode_of(sys.argv[4], sys.argv[5])
    za, zb = np.load(ea / "trajectory.npz"), np.load(eb / "trajectory.npz")
    worst, same_len = 0.0, True
    for k in ("observation.state", "action", "observation.ee_pose"):
        if za[k].shape != zb[k].shape:
            same_len = False
            print(f"{k}: shapes differ {za[k].shape} vs {zb[k].shape}")
            continue
        d = float(np.abs(za[k].astype(np.float64) - zb[k].astype(np.float64)).max())
        worst = max(worst, d)
        print(f"{k}: shape {za[k].shape}, max abs difference {d:.3e}, bit-identical {bool(np.array_equal(za[k], zb[k]))}")
    qa, qb = drawer(ea), drawer(eb)
    if len(qa) == len(qb):
        print(f"drawer joint: max abs difference {float(np.abs(qa - qb).max()):.3e}")
    print("RESULT", "SAME" if same_len and worst <= 1e-5 else "DIFFERENT", f"(largest difference {worst:.3e})")
    sys.exit(0 if same_len and worst <= 1e-5 else 1)

if sys.argv[1] == "metrics":
    root = Path(sys.argv[2])
    atts = {json.loads(l)["raw"]: json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines() if json.loads(l).get("raw")}
    rows = [one(root / name, a) for name, a in sorted(atts.items(), key=lambda kv: kv[1]["seed"])]
    all_att = [json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines()]
    def q(k):
        xs = [r[k] for r in rows if r[k] is not None]
        return f"{st.median(xs):g} [{min(xs):g}..{max(xs):g}]" if xs else "-"
    print(f"demonstrations {len(rows)} saved of {len(all_att)} attempts; seeds {sorted(a['seed'] for a in atts.values())[:1]}..{sorted(a['seed'] for a in atts.values())[-1:]}; "
          f"attempts with self contact {sum(bool(a.get('self_contacts')) for a in all_att)}; failures {[a.get('failure_stage') for a in all_att if not a.get('saved')]}")
    for k in ("frames", "drawer_max", "drawer_final", "final_margin", "cross_step", "release_step", "release_minus_cross"):
        print(f"   {k:20s} {q(k)}")
    print("JSON", json.dumps(rows[0] if len(rows) == 1 else {"n": len(rows)}))
