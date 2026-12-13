"""T3: why is the bottle-yaw bin 0..+30 deg (mod 180) 0 of 7 in two models? Read-only, no simulator.

  nice -n 19 python ~/vla_lab_runs/scripts/diagnose_t3_angle.py > ~/vla_lab_runs/logs/t3_angle_diagnosis.txt

Demonstrations: the 50 baseline + 50 extra T3 demonstrations. Policy: eval_baseline_r1 and eval_t3x100_r1, T3.
Hand orientation = forward kinematics of the commanded joint targets (demonstration `action`, evaluation `actions`).
Hand yaw = direction of the TCP x axis (the axis along which the fingers close) in the robot frame, in degrees;
the fingers are symmetric, so a grasp is the same for yaw and yaw+180, but the ARM is not: the two differ by half a
turn of the wrist. Mount direction = TCP +y of the left hand (where the wrist camera mount sits).
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
import layout_randomization as lr

RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets"
meta = json.loads((dg.REPO / "environments/T03.json").read_text()); spec = meta["randomization"]
LA = [f"left_arm_{i}" for i in range(7)]
fold = lambda y: (np.asarray(y) + 90.0) % 180.0 - 90.0
wrap = lambda y: (np.asarray(y) + 180.0) % 360.0 - 180.0


def layout(seed):
    L = lr.sample(spec, np.random.default_rng(seed), meta=meta)
    return L["ketchup"], L["basket"]


def pose(names, values):
    q = dg.MODEL.q_from_dict({n: float(v) for n, v in zip(names, values)})
    dg.MODEL.fk(q)
    M = dg.MODEL.pose("left")
    return M.translation.copy(), M.rotation.copy()


def yaw_of(R, axis):
    return float(np.degrees(np.arctan2(R[1, axis], R[0, axis])))


# ---------------------------------------------------------------- demonstrations
demos = []
for root in (DATA / "vla_lab/T3/oracle_raw_meta", DATA / "vla_lab_exp/T3_extra50/oracle_raw"):
    for line in (root / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(line)
        k, b = layout(a["seed"])
        d = dict(seed=a["seed"], saved=bool(a["saved"]), yaw=float(k["yaw_deg"]), fy=float(fold(k["yaw_deg"])), kx=k["x"], ky=k["y"], bx=b["x"], by=b["y"], att=a)
        if a["saved"]:
            ep = root / a["raw"]; m = json.loads((ep / "episode.json").read_text()); names = m["joint_names"]
            z = np.load(ep / "trajectory.npz"); act, cmd = z["action"], z["teleop.command"]
            closed = np.array([(c[6] < 0.5) and (c[7] < 0.5) for c in cmd])       # left arm, gripper closed
            i = int(np.argmax(closed))
            p, R = pose(names, act[i])
            la = [names.index(n) for n in LA]
            d.update(close=i, n=len(act), hand_yaw=yaw_of(R, 0), mount_yaw=yaw_of(R, 1), tilt=float(np.degrees(np.arccos(-R[2, 2]))), tcp=p,
                     q_close=act[i, la].astype(float), q30=act[min(30, len(act) - 1), la].astype(float), q50=act[min(50, len(act) - 1), la].astype(float),
                     q0=act[0, la].astype(float), R0=pose(names, act[0])[1], act=act[:, la].astype(float))
        demos.append(d)
S = [d for d in demos if d["saved"]]
print(f"demonstrations: {len(S)} saved of {len(demos)} attempts (seeds {demos[0]['seed']}..{demos[-1]['seed']}); arm: left in all (plan_T3 uses side='left')")
print(f"hand tilt from vertical at the close: median {np.median([d['tilt'] for d in S]):.1f} deg (max {max(d['tilt'] for d in S):.1f})")
ready_yaw = np.median([yaw_of(d["R0"], 0) for d in S])
print(f"READY hand yaw (TCP x axis at step 0): {ready_yaw:+.1f} deg")
# offset between the bottle's layout yaw and the closing axis
off = np.array([wrap(d["hand_yaw"] - d["yaw"]) for d in S]); offm = fold(off)
c = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(2 * offm))), np.mean(np.cos(np.radians(2 * offm)))) / 2))
print(f"closing axis = bottle yaw {c:+.1f} deg (mod 180); spread {np.abs(fold(offm - c)).max():.2f} deg  -> the hand always closes across the bottle's narrow side")
for d in S:
    # which of the two equivalent hand yaws was used: number of half turns relative to (yaw + c)
    d["branch"] = int(np.round(wrap(d["hand_yaw"] - (d["yaw"] + c)) / 180.0)) % 2
    d["rel_ready"] = float(wrap(d["hand_yaw"] - ready_yaw))                # hand yaw relative to READY
    cand = np.array([wrap(d["yaw"] + c - ready_yaw), wrap(d["yaw"] + c + 180 - ready_yaw)])
    d["nearest"] = float(cand[np.argmin(np.abs(cand))])                    # the one vertical() would choose
    d["flipped"] = bool(abs(wrap(d["rel_ready"] - d["nearest"])) > 90)     # the other one = turned by 180 deg for the mount
    tip = np.array([d["kx"], d["ky"]]) + 0.089 * np.array([np.cos(np.radians(d["mount_yaw"])), np.sin(np.radians(d["mount_yaw"]))])
    d["mount_to_basket"] = float(np.linalg.norm(tip - [d["bx"], d["by"]]))
    d["off_xy"] = (d["tcp"][:2] - [d["kx"], d["ky"]]) * 100

print("\n## 1. demonstrations: bottle yaw (mod 180) vs how the oracle grasps")
print("yaw bin | n | hand yaw relative to READY (deg): median [min..max] | turned 180 for the mount (n) | wrist joint left_arm_6 at the close (rad): median [min..max] | steps to the close | TCP minus bottle centre (cm) x / y")
for lo in range(-90, 90, 15):
    rr = [d for d in S if lo <= d["fy"] < lo + 15]
    if not rr:
        print(f"{lo:+4d}..{lo+15:+4d} | 0"); continue
    ry = np.array([d["rel_ready"] for d in rr]); w = np.array([d["q_close"][6] for d in rr]); st = np.array([d["close"] for d in rr]); o = np.array([d["off_xy"] for d in rr])
    print(f"{lo:+4d}..{lo+15:+4d} | {len(rr):2d} | {np.median(ry):+7.1f} [{ry.min():+7.1f}..{ry.max():+7.1f}] | {sum(d['flipped'] for d in rr):2d} | {np.median(w):+.2f} [{w.min():+.2f}..{w.max():+.2f}] | {int(np.median(st))} [{st.min()}..{st.max()}] | {np.median(o[:,0]):+.2f} / {np.median(o[:,1]):+.2f}")
print("\nevery demonstration sorted by bottle yaw (mod 180): yaw | hand yaw rel. READY | nearest candidate | turned for mount | mount tip to basket centre (cm) | left_arm_4,5,6 at the close | close step | seed")
for d in sorted(S, key=lambda d: d["fy"]):
    print(f"  {d['fy']:+6.1f} | {d['rel_ready']:+7.1f} | {d['nearest']:+7.1f} | {'TURNED' if d['flipped'] else '      '} | {100*d['mount_to_basket']:5.1f} | {d['q_close'][4]:+.2f} {d['q_close'][5]:+.2f} {d['q_close'][6]:+.2f} | {d['close']:3d} | {d['seed']}")
# where the discontinuities are
srt = sorted(S, key=lambda d: d["fy"])
print("\njumps of the hand yaw between neighbours in bottle yaw (more than 90 deg):")
for a, b in zip(srt, srt[1:]):
    if abs(wrap(b["rel_ready"] - a["rel_ready"])) > 90 or abs(b["rel_ready"] - a["rel_ready"]) > 90:
        print(f"  between bottle yaw {a['fy']:+.1f} and {b['fy']:+.1f}: hand yaw rel. READY {a['rel_ready']:+.1f} -> {b['rel_ready']:+.1f} ({'mount turn' if a['flipped'] != b['flipped'] else 'nearest-candidate switch'})")
# early difference between the two sides of each boundary
def grp(f):
    return [d for d in S if f(d)]
pos = grp(lambda d: d["rel_ready"] > 0); neg = grp(lambda d: d["rel_ready"] <= 0)
print(f"\nhand yaw relative to READY: positive (turn left) in {len(pos)} demonstrations, negative (turn right) in {len(neg)}")
for name, k in (("step 10", 10), ("step 20", 20), ("step 30", 30), ("step 50", 50)):
    A = np.array([d["act"][min(k, d["n"] - 1)] for d in pos]); B = np.array([d["act"][min(k, d["n"] - 1)] for d in neg])
    diff = np.abs(A.mean(0) - B.mean(0)); within = max(A.std(0).max(), B.std(0).max())
    print(f"  {name}: joint-target difference between the two groups' means: max {diff.max():.2f} rad (joint left_arm_{int(diff.argmax())}), wrist left_arm_6 {diff[6]:.2f} rad; largest within-group sd {within:.2f} rad")

# ---------------------------------------------------------------- oracle failures
print("\n## 2. oracle failures (stage 'hold'): seed | bottle yaw (mod 180) | hand yaw rel. READY the oracle would use | moves done | final ketchup vs basket (cm) | predicate | contacts")
for d in demos:
    if d["saved"]:
        continue
    a = d["att"]; fs = a.get("final_state", {}); ob = fs.get("objects", {})
    cand = np.array([wrap(d["yaw"] + c - ready_yaw), wrap(d["yaw"] + c + 180 - ready_yaw)]); near = float(cand[np.argmin(np.abs(cand))])
    dist = (np.linalg.norm(np.array(ob["ketchup"][:2]) - np.array(ob["basket"][:2])) * 100) if "ketchup" in ob and "basket" in ob else float("nan")
    kz = ob.get("ketchup", [np.nan] * 3)[2]
    mv = [m[0] for m in a.get("moves", [])]
    worst = max(a.get("moves", [[0, 0]]), key=lambda m: m[1])
    print(f"  {d['seed']:3d} | {d['fy']:+6.1f} | {near:+7.1f} | {len(mv)} moves, last '{mv[-1] if mv else '-'}', largest error {100*worst[1]:.1f} cm at '{worst[0]}' | {dist:5.1f} cm, z {kz:.3f} | {fs.get('predicate_parts')} | self {list(a.get('self_contacts', {}))} scene {[(k.split('/')[-1], v['frames']) for k, v in a.get('scene_contacts', {}).items()]} | frames {a.get('frames')}")
okz = [d["att"]["final_state"]["objects"]["ketchup"][2] for d in S if "final_state" in d["att"]]
okd = [np.linalg.norm(np.array(d["att"]["final_state"]["objects"]["ketchup"][:2]) - np.array(d["att"]["final_state"]["objects"]["basket"][:2])) * 100 for d in S if "final_state" in d["att"]]
print(f"  (saved demonstrations: final ketchup z median {np.median(okz):.3f} [{min(okz):.3f}..{max(okz):.3f}], distance to basket centre median {np.median(okd):.1f} cm [{min(okd):.1f}..{max(okd):.1f}])")
bins = np.histogram([d["fy"] for d in demos if not d["saved"]], bins=6, range=(-90, 90))[0]; tot = np.histogram([d["fy"] for d in demos], bins=6, range=(-90, 90))[0]
print(f"  failures per 30-deg bin from -90: {bins.tolist()} of attempts {tot.tolist()}")
fl = [d for d in S if d["flipped"]]
print(f"  saved demonstrations turned for the mount: {len(fl)} of {len(S)}; among the failed attempts the oracle's rule would turn the hand in: see section 3 replica")

# ---------------------------------------------------------------- policy
print("\n## 3. policy at the first grasp of the ketchup (T3)")
def oracle_choice(seed):
    """Nearest demonstration in (bottle yaw mod 180): its hand yaw relative to READY, corrected by the yaw difference."""
    k, b = layout(seed)
    cand = np.array([wrap(k["yaw_deg"] + c - ready_yaw), wrap(k["yaw_deg"] + c + 180 - ready_yaw)])
    return float(cand[np.argmin(np.abs(cand))]), float(cand[np.argmax(np.abs(cand))]), float(fold(k["yaw_deg"]))
for tag in ("eval_baseline_r1", "eval_t3x100_r1"):
    o = dg.analyse("T3", "T3", "ketchup", "first", RUNS / tag, DATA / "vla_lab/T3")
    rows = [r for r in o["rows"] if r["src"] != "demo"]
    out = []
    for r in rows:
        z = np.load(RUNS / tag / "T3" / f"episode_seed{r['seed']}.npz"); a = z["actions"]
        p, R = pose(dg.ARM14, a[r["close"], :14])
        hy = float(wrap(yaw_of(R, 0) - ready_yaw)); near, far, fy = oracle_choice(r["seed"])
        # the fingers are symmetric: compare modulo 180 for "is the closing axis right", and modulo 360 for "which wrist branch"
        axis_err = float(fold(hy - near)); same_branch = abs(wrap(hy - near)) < 90
        out.append(dict(seed=r["seed"], fy=fy, hy=hy, near=near, far=far, axis_err=axis_err, same=same_branch, lifted=r["grp"] == "lifted", ey=100 * r["err"][1], ex=100 * r["err"][0],
                        exy=100 * r["err_xy"], tilt=float(np.degrees(np.arccos(-R[2, 2])))))
    print(f"\n{tag}: {len(out)} first grasps, lifted {sum(x['lifted'] for x in out)}")
    print("yaw bin | n | lifted | closing-axis error (deg, mod 180): median |.| [max] | same wrist branch as the oracle's nearest choice (n) | hand tilt median (deg) | hand error x / y median (cm)")
    for lo in range(-90, 90, 30):
        rr = [x for x in out if lo <= x["fy"] < lo + 30]
        if rr:
            ae = np.abs([x["axis_err"] for x in rr])
            print(f"{lo:+4d}..{lo+30:+4d} | {len(rr):2d} | {sum(x['lifted'] for x in rr):2d} | {np.median(ae):5.1f} [{ae.max():5.1f}] | {sum(x['same'] for x in rr):2d} | {np.median([x['tilt'] for x in rr]):4.1f} | {np.median([x['ex'] for x in rr]):+.1f} / {np.median([x['ey'] for x in rr]):+.1f}")
    ae = np.abs([x["axis_err"] for x in out]); L = np.array([x["lifted"] for x in out])
    print(f"closing-axis error: lifted median {np.median(ae[L]):.1f} deg, missed median {np.median(ae[~L]):.1f} deg; axis error below 15 deg: lifted {int((ae[L] < 15).sum())} of {int(L.sum())}, missed {int((ae[~L] < 15).sum())} of {int((~L).sum())}")
    print("episodes with bottle yaw -30..+60: seed | yaw | oracle hand yaw (nearest / other) | policy hand yaw | axis error | hand error x, y (cm) | lifted")
    for x in sorted([x for x in out if -30 <= x["fy"] < 60], key=lambda x: x["fy"]):
        print(f"  {x['seed']} | {x['fy']:+6.1f} | {x['near']:+7.1f} / {x['far']:+7.1f} | {x['hy']:+7.1f} | {x['axis_err']:+6.1f} | {x['ex']:+5.1f} {x['ey']:+5.1f} | {'LIFTED' if x['lifted'] else 'missed'}")

# ---------------------------------------------------------------- 4. does the hand yaw follow the bottle at all, and does geometry explain lift / miss?
print("\n## 4. hand yaw vs bottle yaw, and a geometric fit test")
W, N, OPEN = 6.75, 4.49, 9.0     # ketchup footprint (cm, from the scene AABB) and the full gripper opening (2 x 4.5 cm)
def extent(delta_deg):            # width of the bottle's footprint along the closing axis when the hand is off by delta
    d = np.radians(delta_deg)
    return abs(W * np.sin(d)) + abs(N * np.cos(d))
print(f"bottle footprint {W} x {N} cm, gripper opening {OPEN} cm: finger clearance per side = (opening - width along the closing axis) / 2")
for dd in (0, 15, 30, 45, 56, 75, 90):
    print(f"   closing axis off by {dd:2d} deg: width {extent(dd):.2f} cm, clearance {(OPEN - extent(dd)) / 2:.2f} cm per side")
rng = np.random.default_rng(0)
for tag in ("eval_baseline_r1", "eval_t3x100_r1"):
    o = dg.analyse("T3", "T3", "ketchup", "first", RUNS / tag, DATA / "vla_lab/T3")
    rows = [r for r in o["rows"] if r["src"] != "demo"]
    X = []
    for r in rows:
        z = np.load(RUNS / tag / "T3" / f"episode_seed{r['seed']}.npz"); a = z["actions"]
        p, R = pose(dg.ARM14, a[r["close"], :14])
        hy_abs = yaw_of(R, 0); k, b = layout(r["seed"])
        near = wrap(np.array([k["yaw_deg"] + c - ready_yaw, k["yaw_deg"] + c + 180 - ready_yaw])); near = float(near[np.argmin(np.abs(near))])
        hy = float(wrap(hy_abs - ready_yaw)); delta = float(fold(hy - near))
        e = np.array(r["err"][:2]) * 100; u = np.array([np.cos(np.radians(hy_abs)), np.sin(np.radians(hy_abs))])
        along = float(e @ u); perp = float(e @ np.array([-u[1], u[0]]))
        X.append(dict(near=near, hy=hy, delta=delta, along=along, perp=perp, clr=(OPEN - extent(delta)) / 2, lifted=r["grp"] == "lifted", moved=r["obj_moved_before"] * 100, exy=100 * r["err_xy"]))
    near = np.array([x["near"] for x in X]); hy = np.array([x["hy"] for x in X]); L = np.array([x["lifted"] for x in X])
    hy_u = np.where(np.abs(hy - near) > 90, wrap(hy + 180), hy)       # same finger axis, the representative nearer to the oracle's
    sl = np.polyfit(near, hy, 1); bs = [np.polyfit(near[k], hy[k], 1)[0] for k in (rng.integers(0, len(near), len(near)) for _ in range(2000))]
    print(f"\n{tag}: policy hand yaw (rel. READY) = {sl[0]:+.2f} x oracle hand yaw {sl[1]:+.1f} deg  [95% bootstrap of the slope {np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  (demonstrations: slope 1)")
    print(f"   policy hand yaw: median {np.median(hy):+.1f} deg, sd {hy.std():.1f} deg, 10-90% {np.percentile(hy, 10):+.0f}..{np.percentile(hy, 90):+.0f}; oracle hand yaw for the same layouts: sd {near.std():.1f} deg, range {near.min():+.0f}..{near.max():+.0f}")
    clr = np.array([x["clr"] for x in X]); al = np.abs([x["along"] for x in X]); pe = np.abs([x["perp"] for x in X]); dl = np.abs([x["delta"] for x in X])
    fit = (al < clr) & (pe < 2.5)
    print(f"   geometric test 'position error along the closing axis < clearance for that yaw error, and across it < 2.5 cm': fits {int(fit.sum())} of {len(X)}; lifted among fits {int(L[fit].sum())}, lifted among non-fits {int(L[~fit].sum())} of {int((~fit).sum())}")
    print(f"   for comparison, 'horizontal error < 2.5 cm' alone: {int((np.array([x['exy'] for x in X]) < 2.5).sum())} inside, lifted among them {int(L[np.array([x['exy'] for x in X]) < 2.5].sum())}, lifted outside {int(L[np.array([x['exy'] for x in X]) >= 2.5].sum())}")
    print("   by closing-axis error: bin (deg) | n | clearance median (cm) | lifted | |error along closing axis| median (cm) | |error across| median (cm)")
    for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 60), (60, 75), (75, 90.01)):
        m = (dl >= lo) & (dl < hi)
        if m.any():
            print(f"      {lo:2.0f}..{hi:2.0f} | {int(m.sum()):2d} | {np.median(clr[m]):.2f} | {int(L[m].sum()):2d} | {np.median(al[m]):.1f} | {np.median(pe[m]):.1f}")
    print(f"   lift rate with small position error (horizontal < 2.5 cm) split by closing-axis error: below 30 deg {int(L[(dl < 30) & (np.array([x['exy'] for x in X]) < 2.5)].sum())} of {int(((dl < 30) & (np.array([x['exy'] for x in X]) < 2.5)).sum())}, 30..60 deg {int(L[(dl >= 30) & (dl < 60) & (np.array([x['exy'] for x in X]) < 2.5)].sum())} of {int(((dl >= 30) & (dl < 60) & (np.array([x['exy'] for x in X]) < 2.5)).sum())}, above 60 deg {int(L[(dl >= 60) & (np.array([x['exy'] for x in X]) < 2.5)].sum())} of {int(((dl >= 60) & (np.array([x['exy'] for x in X]) < 2.5)).sum())}")

# ---------------------------------------------------------------- 5. is the 0..+30 bin special, or are its seven layouts just far from where the hand goes?
print("\n## 5. the seven layouts with bottle yaw 0..+30: position, and what a yaw-blind fit of the hand error predicts")
for tag in ("eval_baseline_r1", "eval_t3x100_r1"):
    o = dg.analyse("T3", "T3", "ketchup", "first", RUNS / tag, DATA / "vla_lab/T3")
    rows = [r for r in o["rows"] if r["src"] != "demo"]
    ky = np.array([layout(r["seed"])[0]["y"] for r in rows]); kx = np.array([layout(r["seed"])[0]["x"] for r in rows]); fy = np.array([float(fold(layout(r["seed"])[0]["yaw_deg"])) for r in rows])
    hy_ = np.array([r["hand_xy"][1] for r in rows]); hx_ = np.array([r["hand_xy"][0] for r in rows]); L = np.array([r["grp"] == "lifted" for r in rows])
    ey = 100 * (hy_ - ky); ex = 100 * (hx_ - kx)
    inb = (fy >= 0) & (fy < 30)
    print(f"\n{tag}: hand y at the close: mean {hy_.mean():.3f} sd {100*hy_.std():.1f} cm (bottle y: mean {ky.mean():.3f} sd {100*ky.std():.1f} cm); hand x mean {hx_.mean():.3f} (bottle x mean {kx.mean():.3f})")
    print(f"   bottle y of the seven 0..+30 layouts: {np.round(ky[inb], 3).tolist()} (mean {ky[inb].mean():.3f}); of the other 43: mean {ky[~inb].mean():.3f}")
    print(f"   hand y in the seven: {np.round(hy_[inb], 3).tolist()} (mean {hy_[inb].mean():.3f}); in the other 43: mean {hy_[~inb].mean():.3f}")
    print(f"   hand error y: seven {np.round(ey[inb], 1).tolist()} (median {np.median(ey[inb]):+.1f}); others median {np.median(ey[~inb]):+.1f}")
    # yaw-blind model: the hand goes to the same place whatever the layout -> error = (mean hand) - bottle
    pred = 100 * (hy_[~inb].mean() - ky[inb])
    print(f"   if the hand simply went to the others' mean hand y, the seven errors would be {np.round(pred, 1).tolist()} (median {np.median(pred):+.1f})")
    for lo in range(-90, 90, 30):
        m = (fy >= lo) & (fy < lo + 30)
        print(f"   yaw {lo:+4d}..{lo+30:+4d}: n {int(m.sum()):2d} | bottle y mean {ky[m].mean():.3f} | hand y mean {hy_[m].mean():.3f} | hand y minus bottle y median {np.median(ey[m]):+.1f} cm | horizontal error < 2.5 cm: {int((np.hypot(ex[m], ey[m]) < 2.5).sum())} | lifted {int(L[m].sum())}")
    # hand y against bottle yaw (sin/cos of 2*yaw) and bottle y
    A = np.c_[ky - ky.mean(), np.sin(np.radians(2 * fy)), np.cos(np.radians(2 * fy)), np.ones(len(ky))]
    cf, *_ = np.linalg.lstsq(A, hy_, rcond=None); pr = A @ cf; r2 = 1 - ((hy_ - pr) ** 2).sum() / ((hy_ - hy_.mean()) ** 2).sum()
    A0 = np.c_[ky - ky.mean(), np.ones(len(ky))]; c0, *_ = np.linalg.lstsq(A0, hy_, rcond=None); r20 = 1 - ((hy_ - A0 @ c0) ** 2).sum() / ((hy_ - hy_.mean()) ** 2).sum()
    print(f"   hand y = {cf[0]:+.2f} x bottle y {100*cf[1]:+.1f} cm x sin(2 yaw) {100*cf[2]:+.1f} cm x cos(2 yaw): R2 {r2:.2f} (bottle y alone: R2 {r20:.2f}); yaw term amplitude {100*np.hypot(cf[1], cf[2]):.1f} cm, hand furthest right at bottle yaw {np.degrees(np.arctan2(-cf[1], -cf[2]))/2:+.0f} deg")

# ---------------------------------------------------------------- 6. errors against the bottle's INITIAL position, and pushes before the close
print("\n## 6. hand error against the bottle's initial position; bottle pushed before the close; by closing-axis error")
for tag in ("eval_baseline_r1", "eval_t3x100_r1"):
    o = dg.analyse("T3", "T3", "ketchup", "first", RUNS / tag, DATA / "vla_lab/T3")
    rows = [r for r in o["rows"] if r["src"] != "demo"]
    Y = []
    for r in rows:
        z = np.load(RUNS / tag / "T3" / f"episode_seed{r['seed']}.npz"); a = z["actions"]
        p, R = pose(dg.ARM14, a[r["close"], :14]); k, b = layout(r["seed"])
        near = wrap(np.array([k["yaw_deg"] + c - ready_yaw, k["yaw_deg"] + c + 180 - ready_yaw])); near = float(near[np.argmin(np.abs(near))])
        delta = abs(float(fold(wrap(yaw_of(R, 0) - ready_yaw) - near)))
        e0 = 100 * np.hypot(r["hand_xy"][0] - k["x"], r["hand_xy"][1] - k["y"])
        Y.append(dict(seed=r["seed"], fy=float(fold(k["yaw_deg"])), delta=delta, e0=e0, ey0=100 * (r["hand_xy"][1] - k["y"]), ex0=100 * (r["hand_xy"][0] - k["x"]),
                      pushed=100 * r["obj_moved_before"], lifted=r["grp"] == "lifted", eclose=100 * r["err_xy"], close=r["close"]))
    D = np.array([y["delta"] for y in Y]); E0 = np.array([y["e0"] for y in Y]); P = np.array([y["pushed"] for y in Y]); L = np.array([y["lifted"] for y in Y]); F = np.array([y["fy"] for y in Y])
    print(f"\n{tag}: initial-position horizontal error < 2.5 cm in {int((E0 < 2.5).sum())} of 50 (lifted {int(L[E0 < 2.5].sum())}); bottle pushed > 1 cm before the close in {int((P > 1).sum())} (lifted {int(L[P > 1].sum())})")
    print("   closing-axis error | n | initial error < 2.5 cm | of those: pushed > 1 cm before the close | of those: lifted | all: pushed > 1 cm | all: lifted")
    for lo, hi in ((0, 30), (30, 60), (60, 90.01)):
        m = (D >= lo) & (D < hi); s = m & (E0 < 2.5)
        print(f"      {lo:2.0f}..{hi:2.0f} deg | {int(m.sum()):2d} | {int(s.sum()):2d} | {int((P[s] > 1).sum()):2d} | {int(L[s].sum()):2d} | {int((P[m] > 1).sum()):2d} | {int(L[m].sum()):2d}")
    print("   bottle yaw bin | n | initial error < 2.5 cm | pushed > 1 cm | closing-axis error median | lifted")
    for lo in range(-90, 90, 30):
        m = (F >= lo) & (F < lo + 30)
        print(f"      {lo:+4d}..{lo+30:+4d} | {int(m.sum()):2d} | {int((E0[m] < 2.5).sum()):2d} | {int((P[m] > 1).sum()):2d} | {np.median(D[m]):4.0f} | {int(L[m].sum()):2d}")
    print("   the seven 0..+30 layouts: seed | bottle yaw | closing-axis error | initial error x, y (cm) | pushed before close (cm) | close step | lifted")
    for y in sorted([y for y in Y if 0 <= y["fy"] < 30], key=lambda y: y["fy"]):
        print(f"      {y['seed']} | {y['fy']:+5.1f} | {y['delta']:4.0f} | {y['ex0']:+5.1f} {y['ey0']:+5.1f} | {y['pushed']:5.1f} | {y['close']:3d} | {'LIFTED' if y['lifted'] else 'missed'}")
    # logistic-free summary: among episodes not pushed, is lift decided by initial error?
    np_ = P <= 1
    print(f"   not pushed ({int(np_.sum())}): initial error < 2.5 cm -> lifted {int(L[np_ & (E0 < 2.5)].sum())} of {int((np_ & (E0 < 2.5)).sum())}; >= 2.5 cm -> lifted {int(L[np_ & (E0 >= 2.5)].sum())} of {int((np_ & (E0 >= 2.5)).sum())}")
