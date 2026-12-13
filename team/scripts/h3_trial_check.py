"""Check one T7 demonstration collected with a shifted handle grasp against the baseline demonstration of the same seed.

  python h3_trial_check.py <raw_root> <seed>      prints the numbers and PASS / FAIL (exit 0 / 1)
"""
import json, sys
from pathlib import Path
import numpy as np

J = "StorageFurniture136_Drawer001_joint"
BASE = Path.home() / "datasets/vla_lab/T7/oracle_raw_meta"


def attempt(root, seed):
    for l in (Path(root) / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(l)
        if a["seed"] == seed:
            return a
    raise SystemExit(f"seed {seed} not in {root}")


def load(root, a):
    ep = Path(root) / a["raw"]
    m = json.loads((ep / "episode.json").read_text())
    z = np.load(ep / "trajectory.npz")
    la = [m["joint_names"].index(f"left_arm_{i}") for i in range(7)]
    q = []
    for line in (ep / "success_state.jsonl").open():
        d = json.loads(line)
        for art in d["articulations"].values():
            jn = art["data"].get("joint_names", [])
            if J in jn:
                q.append(art["data"]["joint_pos"][0][jn.index(J)])
    c, e = z["teleop.command"], z["observation.ee_pose"][:, :3]
    go = c[:, 7] > 0.5
    closes = [i for i in range(1, len(go)) if not go[i] and go[i - 1]]
    opens = [i for i in range(1, len(go)) if go[i] and not go[i - 1]]
    rel = opens[0]
    seg = [i for i in range(rel, len(c)) if abs(c[i, 2]) > 1e-6 and abs(c[i, 0]) < 1e-9 and abs(c[i, 1]) < 1e-9 and e[i, 2] > 1.10]
    up_end = seg[0]
    while up_end + 1 in seg:
        up_end += 1
    bowl0 = [i for i in range(up_end + 1, len(c)) if np.linalg.norm(c[i, :2]) > 1e-9][0]   # first step of the bowl phase
    return dict(n=len(c), act=z["action"][:, la].astype(float), q=np.array(q), closes=closes, opens=opens, rel=rel, up_end=up_end, bowl0=bowl0)


root, seed = sys.argv[1], int(sys.argv[2])
a = attempt(root, seed)
moves = {m[0]: m for m in a["moves"]}
print(f"seed {seed}: saved {a['saved']}, frames {a['frames']}, failure_stage {a['failure_stage']}, self_contacts {a['self_contacts'] or 'none'}")
print("moves:", [(m[0], m[1], m[3]) for m in a["moves"]])
ok = bool(a["saved"]) and not a["self_contacts"]
why = [] if ok else ["not saved or self contact"]
pre = [m for m in a["moves"] if m[0] == "bowl:pregrasp"]
if not pre or pre[0][1] > 0.010:
    ok = False; why.append(f"bowl pregrasp error {pre[0][1] if pre else 'missing'} m (> 0.010)")
if "bowl:place" not in moves or "retreat" not in moves:
    ok = False; why.append("the bowl placing / retreat moves are missing (early success?)")
if a["saved"]:
    t = load(root, a)
    b_att = attempt(BASE, seed)
    b = load(BASE, b_att)
    q = t["q"]
    up = [m for m in a["moves"] if m[0] == "drawer:up"]; rs = [m for m in a["moves"] if m[0] == "drawer:reset"]
    if up and rs and up[0][3] and rs[0][3]:
        dq = abs(rs[0][3][0] - up[0][3][0])
        print(f"drawer during the joint-space return: {up[0][3][0]} -> {rs[0][3][0]} m (change {dq:.3f})")
        if dq > 0.002:
            ok = False; why.append(f"drawer moved {dq:.3f} m during the return move")
    lower = q[t["closes"][1]:] if len(t["closes"]) > 1 else q
    print(f"handle close step {t['closes'][0]} (baseline {b['closes'][0]}), release step {t['rel']} (baseline {b['rel']}), bowl close step {t['closes'][1] if len(t['closes'])>1 else None} (baseline {b['closes'][1]})")
    print(f"drawer at release {q[t['rel']]:.4f} m (baseline {b['q'][b['rel']]:.4f}), max {q.max():.4f}, final {q[-1]:.4f} (baseline final {b['q'][-1]:.4f})")
    print(f"drawer pushed in while the bowl is handled: {lower.max() - lower.min():.4f} m (baseline {(b['q'][b['closes'][1]:].max() - b['q'][b['closes'][1]:].min()):.4f})")
    # bowl phase compared with the baseline, aligned at the step where the gripper closes on the bowl
    ct, cb = t["closes"][1], b["closes"][1]
    pre = np.abs(t["act"][ct - 100:ct + 1] - b["act"][cb - 100:cb + 1])
    k1 = min(t["opens"][1] - ct, b["opens"][1] - cb)
    post = np.abs(t["act"][ct:ct + k1] - b["act"][cb:cb + k1])
    print(f"frames {t['n']} (baseline {b['n']}); left-arm joint targets vs baseline, aligned at the bowl grasp: "
          f"approach+grasp (100 steps) max {pre.max():.4f} rad, mean {pre.mean():.5f}; lift+carry+place ({k1} steps) max {post.max():.4f}, mean {post.mean():.5f}")
    d = pre
    print(f"final bowl position {a['final_state']['objects']['bowl']} (baseline {b_att['final_state']['objects']['bowl']})")
    if t["n"] < b["n"] - 30:
        ok = False; why.append(f"episode much shorter than the baseline ({t['n']} vs {b['n']})")
    if d.max() > 0.5:   # a different elbow branch showed about 1 rad; smaller differences are only reported
        ok = False; why.append(f"arm posture on the way to the bowl differs from the baseline by up to {d.max():.2f} rad")
print("RESULT", "PASS" if ok else "FAIL", "; ".join(why))
sys.exit(0 if ok else 1)
