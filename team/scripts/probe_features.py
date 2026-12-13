"""Linear probe: is the bottle's position in the frozen features that the SmolVLA action expert is given?

  nice -n 19 python ~/vla_lab_runs/scripts/probe_features.py extract   # features of the 100 T3 first frames -> logs/probe/features.npz
  nice -n 19 python ~/vla_lab_runs/scripts/probe_features.py probe     # 5-fold cross-validated ridge readout -> stdout

Inference only (baseline model, checkpoint last); nothing is modified. Feature sets:
  enc_<cam>      vision encoder + connector output (64 tokens x 960 per image), the form embed_prefix() uses
  vlmL<k>_<cam>  value states of VLM layer k for that camera's 64 tokens (the cache the action expert attends to)
  pix_<cam>      the resized-and-padded 512x512 input image averaged down to 32x32x3 (no encoder)
Readouts: mean over tokens, and all tokens. Ridge in the dual form (n = 100), features standardised on the training
fold, regularisation picked by an inner 4-fold split of the training fold. Folds are by episode.
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).parent))
RUNS = Path.home() / "vla_lab_runs"; OUT = RUNS / "logs/probe"; OT = RUNS / "logs/offline_tracking"
SETS = ["T3_base50", "T3_extra50"]
LAYERS = [0, 4, 8, 12, 15]


def extract():
    import torch
    import torch.nn.functional as F
    import offline_tracking as ot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
    torch.set_num_threads(2); OUT.mkdir(parents=True, exist_ok=True)
    path = RUNS / "smolvla_t1_t10/checkpoints/last/pretrained_model"
    policy = SmolVLAPolicy.from_pretrained(str(path)); policy.to("cuda").eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": "cuda"}})
    cams = list(policy.config.image_features)
    print("image features in model order:", cams, "| resize", policy.config.resize_imgs_with_padding, flush=True)
    feats, meta = {}, []
    def add(k, v):
        feats.setdefault(k, []).append(v.float().cpu().numpy())
    for name in SETS:
        recs = ot.load_set(name); ds = LeRobotDataset(repo_id=f"local/{name}", root=ot.SETS[name][0])
        for r in recs:
            it = ds[r["index0"]]
            batch = {k: it[k][None] for k in ("observation.state", "observation.images.front", "observation.images.right", "observation.images.left")} | {"task": [it["task"]]}
            with torch.inference_mode():
                pb = pre(batch)
                images, img_masks = policy.prepare_images(pb); state = policy.prepare_state(pb)
                m = policy.model
                for ci, img in enumerate(images):
                    add(f"enc_{ci}", m.vlm_with_expert.embed_image(img)[0])                      # [64, 960]
                    add(f"pix_{ci}", F.adaptive_avg_pool2d(img, 32)[0].permute(1, 2, 0).reshape(-1))  # 32x32x3
                emb, pad, att = m.embed_prefix(images, img_masks, pb["observation.language.tokens"], pb["observation.language.attention_mask"], state=state)
                _, pkv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                                   inputs_embeds=[emb, None], use_cache=True, fill_kv_cache=True)
                ntok = emb.shape[1]
                for L in LAYERS:
                    v = pkv[L]["value_states"][0]                      # [seq, heads, head_dim] or [seq, dim]
                    v = v.reshape(v.shape[0], -1) if v.shape[0] == ntok else v.transpose(0, 1).reshape(ntok, -1)
                    for ci in range(len(images)):
                        add(f"vlmL{L}_{ci}", v[64 * ci:64 * (ci + 1)])
                    add(f"vlmL{L}_rest", v[64 * len(images):])        # language + state tokens
            meta.append(dict(set=name, episode=r["episode"], seed=r["seed"], obj=r["obj"]))
        print(name, "done; prefix tokens", ntok, "| value state shape", tuple(pkv[0]["value_states"].shape), flush=True)
    np.savez_compressed(OUT / "features.npz", **{k: np.stack(v).astype(np.float32) for k, v in feats.items()})
    (OUT / "meta.json").write_text(json.dumps(dict(cams=cams, episodes=meta)))
    print({k: np.stack(v).shape for k, v in feats.items()})
    # pixel geometry of the bottle in the front image (red pixels near the bottle's expected place), from the raw first frames
    geo = []
    for name in SETS:
        recs = ot.load_set(name); ds = LeRobotDataset(repo_id=f"local/{name}", root=ot.SETS[name][0])
        for r in recs:
            geo.append((r["obj"], (ds[r["index0"]]["observation.images.front"].numpy() * 255).astype(np.uint8)))
    np.savez_compressed(OUT / "front_frames.npz", obj=np.array([g[0] for g in geo]), img=np.stack([g[1] for g in geo]))


def ridge_cv(X, Y, groups, alphas=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)):
    """5-fold CV by episode; dual ridge on standardised features; alpha by inner 4-fold. Returns held-out predictions."""
    n = len(X); P = np.zeros_like(Y, dtype=float)
    def fit_pred(Xa, Ya, Xb, alpha):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        A, B = (Xa - mu) / sd, (Xb - mu) / sd
        ym = Ya.mean(0)
        K = A @ A.T / A.shape[1]
        return (B @ A.T / A.shape[1]) @ np.linalg.solve(K + alpha * np.eye(len(A)), Ya - ym) + ym
    for f in range(5):
        te = groups == f; tr = ~te
        Xa, Ya = X[tr], Y[tr]; inner = np.arange(len(Xa)) % 4
        best, ba = None, None
        for a in alphas:
            err = 0.0
            for g in range(4):
                p = fit_pred(Xa[inner != g], Ya[inner != g], Xa[inner == g], a)
                err += ((p - Ya[inner == g]) ** 2).sum()
            if best is None or err < best:
                best, ba = err, a
        P[te] = fit_pred(Xa, Ya, X[te], ba)
    return P


def probe():
    Z = np.load(OUT / "features.npz"); M = json.loads((OUT / "meta.json").read_text()); cams = M["cams"]; E = M["episodes"]
    obj = np.array([e["obj"] for e in E]); n = len(E)
    rng = np.random.default_rng(0); groups = rng.permutation(n) % 5
    th = np.radians(obj[:, 2])
    T = {"x": obj[:, 0] * 100, "y": obj[:, 1] * 100, "sin2": np.sin(2 * th), "cos2": np.cos(2 * th)}
    # the model's own predicted grasp (base_25K, mean of the 5 noise samples) as extra targets
    pred = {}
    for s in SETS:
        for r in json.loads((OT / f"pred_base_25K_{s}.json").read_text()):
            pred[(s, r["episode"])] = np.mean([q[:2] for q in r["samples"]], axis=0) * 100
    G = np.array([pred[(e["set"], e["episode"])] for e in E])
    T["model grasp x"] = G[:, 0]; T["model grasp y"] = G[:, 1]
    Y = np.c_[[T[k] for k in T]].T; names = list(T)
    print(f"n = {n} first frames (T3 baseline 50 + extra 50), 5 folds by episode. Target spread (sd): " + ", ".join(f"{k} {Y[:, i].std():.2f}" for i, k in enumerate(names)))
    print(f"cameras in model order: {cams}")
    def report(label, X):
        P = ridge_cv(X.reshape(n, -1).astype(np.float64), Y, groups)
        r2 = 1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0); rm = np.sqrt(((P - Y) ** 2).mean(0))
        yaw_r2 = (r2[2] + r2[3]) / 2
        print(f"| {label} | {X.reshape(n, -1).shape[1]} | {rm[0]:.2f} / {r2[0]:+.2f} | {rm[1]:.2f} / {r2[1]:+.2f} | {yaw_r2:+.2f} | {rm[4]:.2f} / {r2[4]:+.2f} | {rm[5]:.2f} / {r2[5]:+.2f} |")
        return r2
    print("\n| features | dims | bottle x: error cm / R2 | bottle y: error cm / R2 | yaw R2 (mean of sin 2θ, cos 2θ) | model's predicted grasp x: error / R2 | model's predicted grasp y: error / R2 |\n|---|---|---|---|---|---|---|")
    nc = len(cams); short = [c.split(".")[-1] for c in cams]
    for kind, key in (("pixels 32x32", "pix_{}"), ("encoder output, mean of 64 tokens", "enc_{}:mean"), ("encoder output, all 64 tokens", "enc_{}")):
        for ci in range(nc):
            k = key.format(ci); X = Z[k.split(":")[0]]
            report(f"{kind}, {short[ci]}", X.mean(1) if k.endswith(":mean") else X)
        k0 = key.split(":")[0]
        allc = np.concatenate([(Z[k0.format(ci)].mean(1) if key.endswith(":mean") else Z[k0.format(ci)].reshape(n, -1)) for ci in range(nc)], axis=1)
        report(f"{kind}, three cameras", allc)
    for L in LAYERS:
        for ci in range(nc):
            report(f"VLM layer {L} values, all 64 tokens, {short[ci]}", Z[f"vlmL{L}_{ci}"])
        report(f"VLM layer {L} values, mean of tokens, three cameras", np.concatenate([Z[f"vlmL{L}_{ci}"].mean(1) for ci in range(nc)], axis=1))
        report(f"VLM layer {L} values, all tokens, three cameras", np.concatenate([Z[f"vlmL{L}_{ci}"].reshape(n, -1) for ci in range(nc)], axis=1))
        report(f"VLM layer {L} values, language + state tokens", Z[f"vlmL{L}_rest"])
    # geometric reference: the bottle's own position as the only feature (what a perfect localiser would give for the model's grasp)
    print("\nreference: predicting the model's grasp from the TRUE bottle position (linear, same folds):")
    P = ridge_cv(np.c_[T["x"], T["y"], T["sin2"], T["cos2"]], Y[:, 4:6], groups, alphas=(1e-6, 1e-3, 1e-1))
    r2 = 1 - ((P - Y[:, 4:6]) ** 2).sum(0) / ((Y[:, 4:6] - Y[:, 4:6].mean(0)) ** 2).sum(0)
    print(f"   model grasp x R2 {r2[0]:+.2f}, model grasp y R2 {r2[1]:+.2f}")
    # pixel geometry of the bottle in the front image
    F = np.load(OUT / "front_frames.npz"); img = F["img"].astype(np.int32); o = F["obj"]          # [n, 3, H, W]
    R, Gc, B = img[:, 0], img[:, 1], img[:, 2]
    red = (R > 120) & (R > 1.8 * Gc) & (R > 1.8 * B)
    H, W = red.shape[1:]
    cen, size = [], []
    for i in range(len(red)):
        ys, xs = np.nonzero(red[i])
        if len(xs) < 20:
            cen.append([np.nan, np.nan]); size.append([np.nan, np.nan]); continue
        # the ketchup is the red blob nearest to where the other frames put it: start from all red pixels, keep the largest cluster by a coarse grid vote
        hist, xe, ye = np.histogram2d(xs, ys, bins=[W // 20, H // 20]); bx, by = np.unravel_index(hist.argmax(), hist.shape)
        m = (np.abs(xs - (xe[bx] + 10)) < 40) & (np.abs(ys - (ye[by] + 10)) < 50)
        cen.append([xs[m].mean(), ys[m].mean()]); size.append([np.ptp(xs[m]) + 1, np.ptp(ys[m]) + 1])
    cen, size = np.array(cen), np.array(size); ok = ~np.isnan(cen[:, 0])
    A = np.c_[o[ok, 0] * 100, o[ok, 1] * 100, np.ones(ok.sum())]
    cu, *_ = np.linalg.lstsq(A, cen[ok, 0], rcond=None); cv, *_ = np.linalg.lstsq(A, cen[ok, 1], rcond=None)
    ru = 1 - ((A @ cu - cen[ok, 0]) ** 2).sum() / ((cen[ok, 0] - cen[ok, 0].mean()) ** 2).sum(); rv = 1 - ((A @ cv - cen[ok, 1]) ** 2).sum() / ((cen[ok, 1] - cen[ok, 1].mean()) ** 2).sum()
    print(f"\nfront camera image {W}x{H}: red blob found in {int(ok.sum())} of {len(ok)} frames; blob size median {np.nanmedian(size[:,0]):.0f} x {np.nanmedian(size[:,1]):.0f} px")
    print(f"   blob centre u (px) = {cu[0]:+.2f} per cm of bottle x {cu[1]:+.2f} per cm of bottle y (R2 {ru:.2f}); v (px) = {cv[0]:+.2f} per cm of x {cv[1]:+.2f} per cm of y (R2 {rv:.2f})")
    s = 512 / max(W, H)
    print(f"   model input: resized by {s:.2f} to {int(W*s)}x{int(H*s)} and padded to 512x512; vision patches 16 px (32x32 grid), connector output 8x8 tokens = 64 px per token")
    print(f"   8 cm of bottle y = {abs(cu[1])*8:.0f} px in the image = {abs(cu[1])*8*s:.0f} px at the model input = {abs(cu[1])*8*s/16:.1f} patches = {abs(cu[1])*8*s/64:.2f} tokens; 8 cm of bottle x = {np.hypot(cu[0], cv[0])*8*s:.0f} px = {np.hypot(cu[0], cv[0])*8*s/64:.2f} tokens")


if __name__ == "__main__":
    {"extract": extract, "probe": probe}[sys.argv[1]]()
