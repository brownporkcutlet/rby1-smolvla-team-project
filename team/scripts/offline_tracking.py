"""Offline tracking diagnosis: does the model's FIRST predicted action chunk already put the object's position
(and yaw) into the grasp, or does the error appear only in closed-loop execution?  No simulator; weights untouched.

  nice -n 19 python ~/vla_lab_runs/scripts/offline_tracking.py run     # inference -> logs/offline_tracking/*.json
  nice -n 19 python ~/vla_lab_runs/scripts/offline_tracking.py table   # tables from the saved predictions

For every demonstration of a set: its first frame (three camera images decoded from the converted dataset, the 16-D
state, the instruction) goes through the same pre-processor as vla_lab/scripts/eval_smolvla.py; the policy predicts
one 50-step chunk for 5 fixed noise samples; the post-processor un-normalises it. The grasp is read at the first
predicted close of the grasping hand's gripper (held >= 3 steps); if the chunk has none, at the demonstration's own
close step, capped at the last chunk step. Joint targets -> forward kinematics -> hand position and hand yaw.
The demonstration's own actions are decoded the same way as a check.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
import layout_randomization as lr

RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets"; OUT = RUNS / "logs/offline_tracking"
SETS = {   # name: (converted dataset, raw records, task, object, grasping hand)
    "T3_base50": (DATA / "vla_lab/T3/oracle", DATA / "vla_lab/T3/oracle_raw_meta", "T3", "ketchup", "left"),
    "T3_extra50": (DATA / "vla_lab_exp/T3_extra50/oracle", DATA / "vla_lab_exp/T3_extra50/oracle_raw", "T3", "ketchup", "left"),
    "T10_base50": (DATA / "vla_lab/T10/oracle", DATA / "vla_lab/T10/oracle_raw_meta", "T10", "alphabet_soup", "left"),
}
CKPTS = [("base_05K", RUNS / "smolvla_t1_t10/checkpoints/005000"), ("base_10K", RUNS / "smolvla_t1_t10/checkpoints/010000"),
         ("base_15K", RUNS / "smolvla_t1_t10/checkpoints/015000"), ("base_20K", RUNS / "smolvla_t1_t10/checkpoints/020000"),
         ("base_25K", RUNS / "smolvla_t1_t10/checkpoints/last"), ("h5_25K", RUNS / "smolvla_t3x100/checkpoints/last")]
if os.environ.get("OT_SETS"):       # "name=dataset_root|raw_root|task|object|hand,...": another list of data sets
    SETS = {kv.split("=")[0]: (Path(v[0]).expanduser(), Path(v[1]).expanduser(), v[2], v[3], v[4]) for kv in os.environ["OT_SETS"].split(",") for v in [kv.split("=")[1].split("|")]}
if os.environ.get("OT_OUT"):
    OUT = Path(os.environ["OT_OUT"]).expanduser()
if os.environ.get("OT_CKPTS"):      # "tag=checkpoint_dir,tag=checkpoint_dir": another list of checkpoints (same data sets, same noise)
    CKPTS = [(kv.split("=")[0], Path(kv.split("=")[1]).expanduser()) for kv in os.environ["OT_CKPTS"].split(",")]
NS = 5
GR = {"right": 14, "left": 15}
wrap = lambda y: (np.asarray(y) + 180.0) % 360.0 - 180.0


def hand_pose(arm14, hand):
    q = dg.MODEL.q_from_dict({n: float(v) for n, v in zip(dg.ARM14, arm14)})
    dg.MODEL.fk(q)
    M = dg.MODEL.pose(hand)
    return M.translation.copy(), float(np.degrees(np.arctan2(M.rotation[1, 0], M.rotation[0, 0])))


def first_close(act, hand, hold=3):
    """first step from which the hand's gripper command stays closed for `hold` steps"""
    c = act[:, GR[hand]] < 0.5
    for i in range(len(c) - hold + 1):
        if c[i:i + hold].all():
            return i
    return None


def decode(act, hand, fallback):
    """(x, y, z, yaw_deg, step, found) of the grasp in an action array [T, 16]."""
    i = first_close(act, hand)
    found = i is not None
    k = i if found else min(fallback, len(act) - 1)
    p, yaw = hand_pose(act[k, :14], hand)
    return [float(p[0]), float(p[1]), float(p[2]), yaw, int(k), bool(found)]


def load_set(name):
    import pandas as pd
    ds_root, raw_root, task, obj, hand = SETS[name]
    meta = json.loads((dg.REPO / f"environments/T{int(task[1:]):02d}.json").read_text()); spec = meta["randomization"]
    df = pd.concat([pd.read_parquet(f) for f in sorted((ds_root / "data").rglob("*.parquet"))]).sort_values("index")
    eps = {int(e): g for e, g in df.groupby("episode_index")}
    raws = []
    for line in (raw_root / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a.get("saved"):
            ep = raw_root / a["raw"]; names = json.loads((ep / "episode.json").read_text())["joint_names"]
            act = np.load(ep / "trajectory.npz")["action"]
            raws.append((a["seed"], act[:, [names.index(n) for n in dg.ARM14]].astype(np.float32)))
    recs = []
    for e, g in sorted(eps.items()):
        A = np.stack(g["action"].to_numpy()).astype(np.float32); S = np.stack(g["observation.state"].to_numpy()).astype(np.float32)
        seed = [s for s, ra in raws if len(ra) == len(A) and np.abs(ra - A[:, :14]).max() < 1e-5]
        assert len(seed) == 1, (name, e, seed)
        L = lr.sample(spec, np.random.default_rng(seed[0]), meta=meta)[obj]
        full = decode(A, hand, len(A) - 1); cut = decode(A[:50], hand, full[4])
        _, ready = hand_pose(S[0, :14], hand)
        recs.append(dict(episode=e, seed=seed[0], index0=int(g["index"].iloc[0]), n=len(A), obj=[L["x"], L["y"], L["yaw_deg"]], demo_full=full, demo_cut=cut, ready_yaw=ready))
    return recs


def run():
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for name in SETS:
        recs = load_set(name)
        ds = LeRobotDataset(repo_id=f"local/{name}", root=SETS[name][0])
        obs = []
        for r in recs:
            it = ds[r["index0"]]
            assert int(it["episode_index"]) == r["episode"] and int(it["frame_index"]) == 0
            obs.append({k: it[k].clone() for k in ("observation.state", "observation.images.front", "observation.images.right", "observation.images.left")} | {"task": it["task"]})
        data[name] = (recs, obs)
        (OUT / f"set_{name}.json").write_text(json.dumps(recs))
        d = np.array([[r["demo_full"][0] - r["obj"][0], r["demo_full"][1] - r["obj"][1]] for r in recs]) * 100
        print(f"SET {name}: {len(recs)} episodes; demonstration grasp minus object (decoded from its own actions): max |x| {np.abs(d[:,0]).max():.2f} cm, max |y| {np.abs(d[:,1]).max():.2f} cm; "
              f"demonstrations closing before step 50: {sum(r['demo_full'][4] < 50 for r in recs)}", flush=True)
    for tag, ck in CKPTS:
        path = ck / "pretrained_model"
        if all((OUT / f"pred_{tag}_{name}.json").exists() for name in SETS):
            print(f"CKPT {tag}: predictions already saved, skipped", flush=True); continue
        t0 = time.monotonic()
        policy = SmolVLAPolicy.from_pretrained(str(path)); policy.to("cuda").eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": "cuda"}})
        cs, md = policy.config.chunk_size, policy.config.max_action_dim
        g = torch.Generator(device="cpu").manual_seed(1000)
        noise = torch.randn(NS, cs, md, generator=g).to("cuda")          # the same 5 noise samples for every observation and checkpoint
        peak = 0
        for name, (recs, obs) in data.items():
            hand = SETS[name][4]; out = []
            for r, o in zip(recs, obs):
                batch = {k: (v[None].repeat(NS, *([1] * v.dim())) if k != "task" else [v] * NS) for k, v in o.items()}
                policy.reset()
                with torch.inference_mode():
                    chunk = policy.predict_action_chunk(pre(batch), noise=noise.clone())
                    act = post(chunk.reshape(NS * cs, -1)).float().cpu().numpy().reshape(NS, cs, -1)
                out.append(dict(episode=r["episode"], seed=r["seed"], samples=[decode(act[s], hand, r["demo_full"][4]) for s in range(NS)]))
            (OUT / f"pred_{tag}_{name}.json").write_text(json.dumps(out))
            peak = max(peak, torch.cuda.max_memory_allocated() // 2**20)
        print(f"CKPT {tag}: done in {time.monotonic() - t0:.0f} s, torch peak {peak} MiB", flush=True)
        del policy, pre, post; torch.cuda.empty_cache()


def slope(x, y, rng):
    if len(x) < 6 or np.std(x) < 1e-6:
        return float("nan"), float("nan"), float("nan")
    a = np.polyfit(x, y, 1)[0]; bs = []
    for _ in range(2000):
        k = rng.integers(0, len(x), len(x))
        if np.std(x[k]) > 1e-6:
            bs.append(np.polyfit(x[k], y[k], 1)[0])
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def table():
    rng = np.random.default_rng(0)
    fmt = lambda s: f"{s[0]:+.2f} [{s[1]:+.2f}, {s[2]:+.2f}]"
    for name in SETS:
        recs = json.loads((OUT / f"set_{name}.json").read_text())
        obj = np.array([r["obj"] for r in recs]); dfull = np.array([r["demo_full"] for r in recs]); dcut = np.array([r["demo_cut"] for r in recs]); ready = np.array([r["ready_yaw"] for r in recs])
        early = dfull[:, 4] < 50
        dyaw = wrap(dfull[:, 3] - ready); norm = np.abs(dyaw) <= 95
        print(f"\n## {name}: {len(recs)} demonstrations, {int(early.sum())} close before step 50; object x sd {100*obj[:,0].std():.1f} cm, y sd {100*obj[:,1].std():.1f} cm")
        print("check on the demonstrations' own actions:")
        print(f"   full length : grasp minus object max {100*np.abs(dfull[:, :2] - obj[:, :2]).max():.2f} cm; slope x {fmt(slope(obj[:,0], dfull[:,0], rng))}, y {fmt(slope(obj[:,1], dfull[:,1], rng))}")
        e = np.hypot(*(dcut[:, :2] - obj[:, :2]).T) * 100
        print(f"   first 50 steps only (what a chunk can show): distance to the object median {np.median(e):.1f} cm (closing before 50: {np.median(e[early]):.1f}, later: {np.median(e[~early]) if (~early).any() else float('nan'):.1f}); "
              f"slope x {fmt(slope(obj[:,0], dcut[:,0], rng))}, y {fmt(slope(obj[:,1], dcut[:,1], rng))}")
        print("| checkpoint | subset | n | slope x [95%] | slope y [95%] | distance to object: median (cm) | within 2.5 cm | hand-yaw slope vs demonstration [95%] | sd between the 5 noise samples x / y (cm) | predicted close step: median [10-90%], chunks with a close |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for tag, _ in CKPTS:
            f = OUT / f"pred_{tag}_{name}.json"
            if not f.exists():
                continue
            P = np.array([[s[:5] + [float(s[5])] for s in r["samples"]] for r in json.loads(f.read_text())])   # [episode, sample, 6]
            m = P[:, :, :2].mean(1); sdn = P[:, :, :2].std(1) * 100
            pyaw = wrap(np.degrees(np.arctan2(np.sin(np.radians(P[:, :, 3])).mean(1), np.cos(np.radians(P[:, :, 3])).mean(1))) - ready)
            for sub, msk in (("all", np.ones(len(recs), bool)), ("demo closes < 50", early), ("demo closes >= 50", ~early)):
                if msk.sum() < 6:
                    continue
                d = np.hypot(*(m[msk] - obj[msk, :2]).T) * 100
                ys = slope(dyaw[msk & norm], pyaw[msk & norm], rng) if np.std(dyaw[msk & norm]) > 2.0 else (float("nan"),) * 3   # fixed-yaw grasps: no slope
                st = P[msk][:, :, 4].ravel(); fnd = P[msk][:, :, 5].ravel() > 0.5
                print(f"| {tag} | {sub} | {int(msk.sum())} | {fmt(slope(obj[msk,0], m[msk,0], rng))} | {fmt(slope(obj[msk,1], m[msk,1], rng))} | {np.median(d):.1f} | {int((d < 2.5).sum())}/{int(msk.sum())} | {fmt(ys)} | "
                      f"{np.median(sdn[msk,0]):.2f} / {np.median(sdn[msk,1]):.2f} | {np.median(st[fnd]) if fnd.any() else float('nan'):.0f} [{np.percentile(st[fnd],10) if fnd.any() else float('nan'):.0f}-{np.percentile(st[fnd],90) if fnd.any() else float('nan'):.0f}], {int(fnd.sum())}/{len(fnd)} |")
        # robustness: only the noise samples whose chunk contains a close (no fallback step), per-episode mean over those
        print("only samples whose chunk contains a predicted close (no fallback): checkpoint | episodes with >= 1 such sample | slope x | slope y | distance median (cm) | within 2.5 cm")
        for tag, _ in CKPTS:
            f = OUT / f"pred_{tag}_{name}.json"
            if not f.exists():
                continue
            J = json.loads(f.read_text()); mm, oo = [], []
            for r, rec in zip(J, recs):
                ok = [s_[:2] for s_ in r["samples"] if s_[5]]
                if ok:
                    mm.append(np.mean(ok, axis=0)); oo.append(rec["obj"][:2])
            mm, oo = np.array(mm), np.array(oo)
            if len(mm) >= 6:
                d = np.hypot(*(mm - oo).T) * 100
                print(f"   {tag} | {len(mm)} | {fmt(slope(oo[:,0], mm[:,0], rng))} | {fmt(slope(oo[:,1], mm[:,1], rng))} | {np.median(d):.1f} | {int((d < 2.5).sum())}/{len(mm)}")
        # where does the predicted hand go when it is wrong: mean position vs mean object position
        f = OUT / f"pred_{CKPTS[0][0]}_{name}.json"
        if f.exists():
            P = np.array([[s[:5] for s in r["samples"]] for r in json.loads(f.read_text())]); m = P[:, :, :2].mean(1)
            print(f"{CKPTS[0][0]}: predicted grasp mean ({m[:,0].mean():.3f}, {m[:,1].mean():.3f}), sd ({100*m[:,0].std():.1f}, {100*m[:,1].std():.1f}) cm; object mean ({obj[:,0].mean():.3f}, {obj[:,1].mean():.3f}), sd ({100*obj[:,0].std():.1f}, {100*obj[:,1].std():.1f}) cm; "
                  f"correlation predicted-vs-object x {np.corrcoef(obj[:,0], m[:,0])[0,1]:+.2f}, y {np.corrcoef(obj[:,1], m[:,1])[0,1]:+.2f}")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
