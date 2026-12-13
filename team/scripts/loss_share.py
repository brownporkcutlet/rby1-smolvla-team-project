"""How much of the training error could the object's position explain at all?  CPU only, read-only.

  nice -n 19 python ~/vla_lab_runs/scripts/loss_share.py > ~/vla_lab_runs/logs/loss_share.txt

Actions of the 500 baseline demonstrations, normalised with the mean/std of the baseline merge (the training
normalisation). A "mean-trajectory predictor" outputs, for a task, the per-step mean over that task's 50
demonstrations. E_mean = its mean squared error per action dimension (variance around the mean trajectory).
E_pos = the part of E_mean that a linear function of the layout (x, y, sin 2*yaw, cos 2*yaw of every randomised
target object) removes, cross-validated over demonstrations (5 folds, ridge). Three alignments of the step axis:
by step index, by the first gripper close, by progress (each demonstration resampled to 200 points).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
REPO = Path.home() / "lightwheel_rby1_transfer"; sys.path.insert(0, str(REPO / "scripts"))
import layout_randomization as lr

DATA = Path.home() / "datasets/vla_lab"
st = json.loads((DATA / "merged/RBY1-T1-T10-Oracle/meta/stats.json").read_text())["action"]
MEAN, STD = np.array(st["mean"]), np.array(st["std"])
NAMES = json.loads((DATA / "T3/oracle/meta/info.json").read_text())["features"]["action"]["names"]
ARM = [n for n in NAMES if "arm" in n]
RAWORDER = None


def load(task):
    root = DATA / task / "oracle"; raw = DATA / task / "oracle_raw_meta"
    meta = json.loads((REPO / f"environments/T{int(task[1:]):02d}.json").read_text()); spec = meta.get("randomization")
    df = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))]).sort_values("index")
    raws = []
    for line in (raw / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a.get("saved"):
            ep = raw / a["raw"]; names = json.loads((ep / "episode.json").read_text())["joint_names"]
            act = np.load(ep / "trajectory.npz")["action"]
            raws.append((a["seed"], act[:, [names.index(n) for n in ARM]].astype(np.float32)))
    eps = []; used = set()
    for e, g in sorted(df.groupby("episode_index"), key=lambda kv: kv[0]):
        A = np.stack(g["action"].to_numpy()).astype(np.float64)
        seed = [s for s, ra in raws if s not in used and len(ra) == len(A) and np.abs(ra - A[:, :14]).max() < 1e-5]
        assert len(seed) >= 1, (task, e, seed)       # identical demonstrations (fixed scenes): take them in order
        used.add(seed[0])
        feats, fn = [], []
        if spec is not None:
            L = lr.sample(spec, np.random.default_rng(seed[0]), meta=meta)
            for o, v in spec["objects"].items():
                if v.get("target") and o in L:
                    th = np.radians(L[o]["yaw_deg"])
                    feats += [L[o]["x"] * 100, L[o]["y"] * 100, np.sin(2 * th), np.cos(2 * th)]; fn += [f"{o}.x", f"{o}.y", f"{o}.sin2yaw", f"{o}.cos2yaw"]
        closed = (A[:, 14] < 0.5) | (A[:, 15] < 0.5)
        eps.append(dict(a=(A - MEAN) / STD, close=int(np.argmax(closed)) if closed.any() else len(A) - 1, f=np.array(feats), fn=fn, seed=seed[0]))
    return eps


def align(eps, how):
    """-> array [n, T, 16] with NaN where a demonstration has no value"""
    n = len(eps)
    if how == "progress":
        out = np.stack([np.stack([np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(e["a"])), e["a"][:, d]) for d in range(16)], axis=1) for e in eps]); return out, None
    off = max(e["close"] for e in eps) if how == "close" else 0
    T = max((off - e["close"] if how == "close" else 0) + len(e["a"]) for e in eps)
    out = np.full((n, T, 16), np.nan)
    for i, e in enumerate(eps):
        s = off - e["close"] if how == "close" else 0
        out[i, s:s + len(e["a"])] = e["a"]
    return out, off


def cv_resid(R, Z, folds=5, alpha=1.0):
    """R [n, k] residuals (already mean-removed), Z [n, p] features -> held-out squared error [k] of ridge on Z"""
    n = len(R); idx = np.arange(n) % folds; err = np.zeros(R.shape[1])
    for f in range(folds):
        tr, te = idx != f, idx == f
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
        A = np.c_[(Z[tr] - mu) / sd]; B = np.c_[(Z[te] - mu) / sd]
        rm = R[tr].mean(0)
        W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (R[tr] - rm))
        err += (((B @ W + rm) - R[te]) ** 2).sum(0)
        # the mean-only predictor on the same split, for a like-for-like comparison
    return err / n


def mean_only_cv(R, folds=5):
    n = len(R); idx = np.arange(n) % folds; err = np.zeros(R.shape[1])
    for f in range(folds):
        tr, te = idx != f, idx == f
        err += ((R[tr].mean(0) - R[te]) ** 2).sum(0)
    return err / n


def analyse(eps, how, window=None, feat_cols=None):
    X, off = align(eps, how)
    Z = np.stack([e["f"] for e in eps]) if len(eps[0]["f"]) else None
    if Z is not None and feat_cols is not None:
        Z = Z[:, feat_cols]
    steps = range(X.shape[1])
    if window is not None and how == "close":
        steps = range(max(off + window[0], 0), min(off + window[1], X.shape[1]))
    tot_mean, tot_pos, cnt = 0.0, 0.0, 0
    for t in steps:
        ok = ~np.isnan(X[:, t, 0])
        if ok.sum() < 25:
            continue
        R = X[ok, t, :]
        em = mean_only_cv(R)                                   # held-out error of the mean-trajectory predictor, per dim
        ep = cv_resid(R, Z[ok]) if Z is not None else em       # held-out error with the layout added
        w = ok.sum()                                           # weight by the number of frames at this step
        tot_mean += em.sum() * w; tot_pos += (em - ep).sum() * w; cnt += 16 * w
    if cnt == 0:
        return float('nan'), float('nan'), 0
    return tot_mean / cnt, tot_pos / cnt, cnt // 16


TASKS = [f"T{i}" for i in range(1, 11)]
allE = {t: load(t) for t in TASKS}
print("normalisation (baseline merge): action std per dimension:", {n: round(float(s), 2) for n, s in zip(NAMES, STD)})
print("layout features per task:", {t: allE[t][0]["fn"] for t in TASKS})
print("\nE_mean = held-out mean squared error of the task-mean-trajectory predictor, per action dimension, normalised units (5 folds over demonstrations)")
print("E_pos  = how much of it a linear function of the layout removes (held-out); share = E_pos / E_mean")
print("| scope | alignment | frames | E_mean | E_pos | share | E_pos relative to the per-dimension training loss 0.014 |\n|---|---|---|---|---|---|---|")
for how in ("index", "close", "progress"):
    tm = tp = tc = 0
    per = {}
    for t in TASKS:
        em, ep, c = analyse(allE[t], how); per[t] = (em, ep, c); tm += em * c; tp += ep * c; tc += c
    print(f"| all 10 tasks | {how} | {tc} | {tm/tc:.4f} | {tp/tc:.5f} | {100*tp/tm:.1f}% | {100*(tp/tc)/0.014:.1f}% |")
    for t in ("T3", "T10"):
        em, ep, c = per[t]
        print(f"| {t} | {how} | {c} | {em:.4f} | {ep:.5f} | {100*ep/em:.1f}% | {100*ep/0.014:.1f}% |")
    if how == "index":
        print("| (every task, index alignment) | | | " + " ".join(f"{t} {per[t][0]:.3f}/{per[t][1]:.4f}" for t in TASKS) + " | | | |")
for t in ("T3", "T10"):
    em, ep, c = analyse(allE[t], "close", window=(-50, 0))
    print(f"| {t}, the 50 steps before the first close | close | {c} | {em:.4f} | {ep:.5f} | {100*ep/em:.1f}% | {100*ep/0.014:.1f}% |")
    em, ep, c = analyse(allE[t], "close", window=(-10, 0))
    print(f"| {t}, the 10 steps before the first close | close | {c} | {em:.4f} | {ep:.5f} | {100*ep/em:.1f}% | {100*ep/0.014:.1f}% |")
# T3: position only vs position + yaw
fn = allE["T3"][0]["fn"]; pos_cols = [i for i, n in enumerate(fn) if n.endswith(".x") or n.endswith(".y")]; kpos = [i for i, n in enumerate(fn) if n in ("ketchup.x", "ketchup.y")]
for label, cols in (("T3 close-aligned, bottle x,y only", kpos), ("T3 close-aligned, all target positions (no yaw)", pos_cols), ("T3 close-aligned, positions + yaw", None)):
    em, ep, c = analyse(allE["T3"], "close", feat_cols=cols); em2, ep2, _ = analyse(allE["T3"], "close", window=(-50, 0), feat_cols=cols)
    print(f"{label}: whole episode E_pos {ep:.5f} ({100*ep/em:.1f}% of E_mean {em:.4f}); 50 steps before the close E_pos {ep2:.5f} ({100*ep2/em2:.1f}% of {em2:.4f})")

# per joint: what a 2 cm left-right shift of the grasped object is in normalised action units, just before the close
print("\nper action dimension, at the step before the first close: change of the normalised action for a 2 cm shift of the object in y (and in x), from a linear fit over the 50 demonstrations")
for t, obj in (("T3", "ketchup"), ("T10", "alphabet_soup")):
    eps = allE[t]; fn = eps[0]["fn"]; X, off = align(eps, "close"); R = X[:, off - 1, :]
    Z = np.stack([e["f"] for e in eps]); A = np.c_[Z - Z.mean(0), np.ones(len(Z))]
    W, *_ = np.linalg.lstsq(A, R, rcond=None)
    iy, ix = fn.index(f"{obj}.y"), fn.index(f"{obj}.x")
    dy = W[iy] * 2.0; dx = W[ix] * 2.0
    print(f"{t} ({obj}): 2 cm in y -> " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(NAMES, dy) if abs(v) > 0.01) + f"  | sum of squares over 16 dims {float((dy**2).sum()):.4f} (mean per dim {float((dy**2).mean()):.5f})")
    print(f"      2 cm in x -> " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(NAMES, dx) if abs(v) > 0.01) + f"  | sum of squares {float((dx**2).sum()):.4f} (mean per dim {float((dx**2).mean()):.5f})")
    print(f"      in radians, 2 cm in y: " + ", ".join(f"{n} {v*s:+.3f}" for n, v, s in zip(NAMES, dy, STD) if abs(v) > 0.01))
    # how long the position matters: mean-square effect of the full layout over the close-aligned timeline, in 25-step bins
    bins = []
    for lo in range(-75, 150, 25):
        em, ep, c = analyse(eps, "close", window=(lo, lo + 25))
        bins.append(f"{lo:+d}..{lo+25:+d}: {ep:.4f}/{em:.4f}")
    print(f"      E_pos / E_mean by 25-step bins around the first close: " + " | ".join(bins))

# x-only against y-only: which coordinate of the grasped object carries the error that the loss can see?
print("\nwhich coordinate carries it (held-out, close-aligned): scope | features | E_pos | share of E_mean")
for t, obj in (("T10", "alphabet_soup"), ("T3", "ketchup")):
    fn = allE[t][0]["fn"]
    for label, win in (("the 50 steps before the first close", (-50, 0)), ("whole episode", None)):
        for fl, cols in ((f"{obj} x only", [fn.index(f"{obj}.x")]), (f"{obj} y only", [fn.index(f"{obj}.y")]), (f"{obj} x and y", [fn.index(f"{obj}.x"), fn.index(f"{obj}.y")]), ("all layout features", None)):
            em, ep, c = analyse(allE[t], "close", window=win, feat_cols=cols)
            print(f"   {t}, {label} | {fl} | {ep:.5f} | {100*ep/em:.1f}% of {em:.4f}")
