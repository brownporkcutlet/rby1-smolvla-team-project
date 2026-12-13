"""H5 pre-check (no simulator): where is the T3 ketchup in the demonstrations and in the public evaluation seeds?

The layout of a seed is drawn by scripts/layout_randomization.sample(spec, default_rng(seed), meta) and nothing else,
so it can be recomputed here for any seed. Checked against the recorded layouts of the saved demonstrations and against
the object position in the evaluation traces. Also relates the baseline policy's hand error at the grasp to the bottle's
yaw (the oracle turns the hand to the bottle's narrow side, so yaw is a third thing the policy has to read).

  conda activate lerobot-arena && python ~/vla_lab_runs/scripts/h5_t3_positions.py [extra seed start] [extra seed end]
"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(Path(__file__).parent))
import layout_randomization as lr  # noqa: E402

TASK, OBJ = "T3", "ketchup"
meta = json.loads((REPO / "environments/T03.json").read_text())
spec = meta["randomization"]
DATA = Path.home() / "datasets/vla_lab/T3"; RUNS = Path.home() / "vla_lab_runs"


def lay(seed):
    v = lr.sample(spec, np.random.default_rng(seed), meta=meta)[OBJ]
    return np.array([v["x"], v["y"], v["yaw_deg"]])


att = [json.loads(l) for l in (DATA / "oracle_raw_meta/oracle_attempts.jsonl").read_text().splitlines()]
saved = [a["seed"] for a in att if a["saved"]]; failed = [a["seed"] for a in att if not a["saved"]]
# 1) the recomputed layout equals the recorded one
worst = 0.0
for a in att:
    if a["saved"]:
        rec = json.loads((DATA / "oracle_raw_meta" / a["raw"] / "initial_state.json").read_text())["layout"]["objects_robot_frame"][OBJ]
        worst = max(worst, float(np.abs(lay(a["seed"]) - [rec["x"], rec["y"], rec["yaw_deg"]]).max()))
print(f"recomputed vs recorded layout of the {len(saved)} saved demonstrations: max difference {worst:.2e}")
ev_seeds = list(range(100000, 100050))
worst = 0.0
for s in ev_seeds:
    z = np.load(RUNS / f"eval_baseline_r1/T3/episode_seed{s}.npz")
    t = json.loads(z["trace"][0])
    worst = max(worst, float(np.abs(lay(s)[:2] - np.asarray(t[OBJ])[:2]).max()))
print(f"recomputed vs evaluation trace (step 0 object position), 50 seeds: max difference {100 * worst:.2f} cm")

D = np.array([lay(s) for s in saved]); F = np.array([lay(s) for s in failed]); E = np.array([lay(s) for s in ev_seeds])
print(f"\nspec: x {spec['objects'][OBJ]['x']}, y {spec['objects'][OBJ]['y']}, yaw {spec['objects'][OBJ]['yaw_deg']}")


def line(name, A):
    print(f"{name:34s} n={len(A):3d}  x {A[:,0].min():.3f}..{A[:,0].max():.3f} (sd {100*A[:,0].std():.2f} cm)   y {A[:,1].min():.3f}..{A[:,1].max():.3f} (sd {100*A[:,1].std():.2f} cm)")


line("demonstrations (saved seeds)", D); line("evaluation seeds 100000..100049", E)
out_box = [(s, e) for s, e in zip(ev_seeds, E) if not (D[:, 0].min() <= e[0] <= D[:, 0].max() and D[:, 1].min() <= e[1] <= D[:, 1].max())]
print(f"evaluation layouts outside the demonstrations' x-y bounding box: {len(out_box)} of 50" + ("".join(f"\n   seed {s}: x {e[0]:.3f} y {e[1]:.3f}" for s, e in out_box)))


def fold(y):  # the narrow side repeats every 180 deg
    return (y + 90.0) % 180.0 - 90.0


def nn(A, B, yaw_w=0.0):
    """distance from each row of A to its nearest row of B: xy in cm (+ optional yaw term, cm per degree)"""
    d = np.linalg.norm(A[:, None, :2] - B[None, :, :2], axis=2) * 100
    if yaw_w:
        dy = np.abs(fold(A[:, None, 2] - B[None, :, 2]))
        d = np.sqrt(d ** 2 + (yaw_w * dy) ** 2)
    return d.min(1)


d = nn(E, D)
print(f"distance from an evaluation layout to the nearest demonstration (x-y): median {np.median(d):.2f} cm, 90% {np.percentile(d, 90):.2f}, max {d.max():.2f}")
i = np.abs(fold(E[:, None, 2] - D[None, :, 2])); j = np.linalg.norm(E[:, None, :2] - D[None, :, :2], axis=2) * 100
close = ((j < 1.5) & (i < 15)).sum(1)
print(f"evaluation layouts that have a demonstration within 1.5 cm AND 15 deg of bottle yaw (mod 180): {(close > 0).sum()} of 50")
print(f"failed baseline seeds {failed} (oracle 'hold' failure, not in the data):")
for s, f in zip(failed, F):
    print(f"   seed {s}: x {f[0]:.3f} y {f[1]:.3f} yaw {f[2]:+.0f} (mod 180: {fold(f[2]):+.0f})")
print(f"yaw (mod 180) of the saved demonstrations: histogram over 6 bins of 30 deg from -90: {np.histogram(fold(D[:,2]), bins=6, range=(-90, 90))[0].tolist()}")
print(f"yaw (mod 180) of the evaluation layouts:                                           {np.histogram(fold(E[:,2]), bins=6, range=(-90, 90))[0].tolist()}")

if len(sys.argv) > 2:
    a, b = int(sys.argv[1]), int(sys.argv[2])
    X = np.array([lay(s) for s in range(a, b + 1)]); line(f"candidate extra seeds {a}..{b}", X)
    D2 = np.r_[D, X]
    d2 = nn(E, D2); j2 = np.linalg.norm(E[:, None, :2] - D2[None, :, :2], axis=2) * 100; i2 = np.abs(fold(E[:, None, 2] - D2[None, :, 2]))
    print(f"with them (if all were saved): nearest demonstration median {np.median(d2):.2f} cm, 90% {np.percentile(d2, 90):.2f}; within 1.5 cm AND 15 deg: {(((j2 < 1.5) & (i2 < 15)).sum(1) > 0).sum()} of 50")

# 2) the baseline policy's hand error at the grasp against the bottle yaw
import diagnose_grasp as dg  # noqa: E402

o = dg.analyse("T3", "T3", OBJ, "first", RUNS / "eval_baseline_r1", DATA)
rows = [r for r in o["rows"] if r["src"] != "demo"]
yaw = np.array([fold(lay(r["seed"])[2]) for r in rows]); ex = np.array([r["err"][0] for r in rows]) * 100; ey = np.array([r["err"][1] for r in rows]) * 100
lifted = np.array([r["grp"] == "lifted" for r in rows])
print(f"\nbaseline policy, {len(rows)} first grasps of the ketchup: lifted {lifted.sum()}, missed {(~lifted).sum()}")
print("bottle yaw (mod 180) bin | n | lifted | hand error y median (cm) | |error xy| median (cm)")
for lo in range(-90, 90, 30):
    m = (yaw >= lo) & (yaw < lo + 30)
    if m.any():
        print(f"   {lo:+4d}..{lo+30:+4d} | {m.sum():2d} | {lifted[m].sum():2d} | {np.median(ey[m]):+5.1f} | {np.median(np.hypot(ex[m], ey[m])):.1f}")
ox = np.array([r["obj_xy"][0] for r in rows]); oy = np.array([r["obj_xy"][1] for r in rows]); hy = np.array([r["hand_xy"][1] for r in rows]); hx = np.array([r["hand_xy"][0] for r in rows])
A = np.c_[ox - ox.mean(), oy - oy.mean(), np.sin(np.radians(2 * yaw)), np.cos(np.radians(2 * yaw)), np.ones(len(rows))]
for name, t in (("hand x", hx), ("hand y", hy)):
    c, res, *_ = np.linalg.lstsq(A, t, rcond=None)
    pred = A @ c; r2 = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    print(f"{name} at the grasp = {c[0]:+.2f}*obj_x {c[1]:+.2f}*obj_y {100*c[2]:+.1f}cm*sin(2yaw) {100*c[3]:+.1f}cm*cos(2yaw)   R2 {r2:.2f}   (sd of {name}: {100*t.std():.1f} cm; sd of object x {100*ox.std():.1f}, y {100*oy.std():.1f})")
# nearest demonstration (x-y) of each evaluation layout against the outcome
dn = nn(np.array([lay(r["seed"]) for r in rows]), D)
print(f"nearest-demonstration distance (x-y): lifted median {np.median(dn[lifted]):.2f} cm, missed median {np.median(dn[~lifted]):.2f} cm")
