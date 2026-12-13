"""F15 pre-flight on the CPU (no GPU, no simulator): does HIDE_STATE_DIMS=14,15 do exactly one thing?
 (a) training side: lerobot_train's own make_pre_post_processors call (dataset statistics + overrides), wrapped by train_screen.py;
     the two finger-opening columns of observation.state must be 0 after the pipeline.
 (c) every other state column, the actions (16 columns, gripper commands included) and the images must be bit-identical to the unwrapped pipeline.
 (b) the processors are saved the way a checkpoint saves them, put next to F10's weights, and loaded with the calls of eval_smolvla.py
     (SmolVLAPolicy.from_pretrained + make_pre_post_processors(policy.config, pretrained_path=...)); the value that reaches the model's
     state projection is captured with a hook, and select_action + the action un-normaliser must run.
Usage: python f15_cpu_check.py <output pretrained_model dir>     (writes the alias model F10 weights + hidden-state normaliser there)"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HIDE_STATE_DIMS"] = "14,15"
OUT = sys.argv[1]; sys.argv = ["x", "--max-vram-gb", "1"]
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import train_screen as ts                                   # installs the wrapper exactly as a training run does
from lerobot.scripts import lerobot_train as T
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.normalize_processor import NormalizerProcessorStep
assert T.make_pre_post_processors is not T._ts_make0, "the wrapper is not installed"
F10 = Path.home() / "vla_lab_runs/smolvla_f10/checkpoints/050000/pretrained_model"
DATA = Path.home() / "datasets/vla_lab_exp/merged/RBY1-T1-T10-demo800"
RENAME = {"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (" | " + detail if detail else ""), flush=True)

# ---- training side: the kwargs of lerobot_train.py lines 249-285 --------------------------------------------------------------
cfg = PreTrainedConfig.from_pretrained(str(F10)); cfg.pretrained_path = "lerobot/smolvla_base"; cfg.device = "cpu"
meta = LeRobotDatasetMetadata("local/RBY1-T1-T10-Oracle", root=DATA)
from lerobot.datasets.factory import IMAGENET_STATS           # make_dataset() does this before lerobot_train builds the processors (use_imagenet_stats, default on)
for key in meta.camera_keys:
    for stats_type, stats in IMAGENET_STATS.items():
        meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)
kw = dict(policy_cfg=cfg, pretrained_path=cfg.pretrained_path, dataset_stats=meta.stats,
          preprocessor_overrides={"device_processor": {"device": "cpu"},
                                  "normalizer_processor": {"stats": meta.stats, "features": {**cfg.input_features, **cfg.output_features}, "norm_map": cfg.normalization_mapping},
                                  "rename_observations_processor": {"rename_map": RENAME}},
          postprocessor_overrides={"unnormalizer_processor": {"stats": meta.stats, "features": cfg.output_features, "norm_map": cfg.normalization_mapping}})
std_before = np.array(meta.stats["observation.state"]["std"]).copy()
pre0, post0 = T._ts_make0(**kw)                             # lerobot's own
pre1, post1 = T.make_pre_post_processors(**kw)              # what the F15 training will get
check("dataset statistics object not modified", np.array_equal(std_before, np.array(meta.stats["observation.state"]["std"])))
df = pd.read_parquet(DATA / "data/chunk-000/file-000.parquet")
rows = np.r_[0:8, 40:72, 180:204]                            # frames around the first close and the first release of episode 0
st = torch.tensor(np.stack(df["observation.state"].to_numpy()[rows]), dtype=torch.float32)
ac = torch.tensor(np.stack(df["action"].to_numpy()[np.minimum(rows[:, None] + np.arange(50)[None], len(df) - 1)].reshape(-1)).reshape(len(rows), 50, 16), dtype=torch.float32)
g = torch.Generator().manual_seed(0)
def batch():
    b = {"observation.state": st.clone(), "action": ac.clone(), "task": ["Pick up the alphabet soup and the tomato sauce, and put them in the basket."] * len(rows)}
    for k in RENAME: b[k] = torch.rand(len(rows), 3, 96, 128, generator=torch.Generator().manual_seed(1))
    return b
o0, o1 = pre0(batch()), pre1(batch())
s0, s1 = o0["observation.state"], o1["observation.state"]
print(f"raw finger-opening columns in these {len(rows)} frames: min {st[:, 14:].min():.2f}, max {st[:, 14:].max():.2f}; lerobot's normalised values: min {s0[:, 14:].min():.2f}, max {s0[:, 14:].max():.2f}")
check("(a) training: finger-opening columns are 0 after the pipeline", float(s1[:, 14:].abs().max()) == 0.0, f"max |value| {float(s1[:, 14:].abs().max()):.2e}")
check("(c) training: the 14 arm state columns are bit-identical", torch.equal(s0[:, :14], s1[:, :14]))
check("(c) training: normalised actions (all 16 columns) are bit-identical", torch.equal(o0["action"], o1["action"]))
check("(c) training: images, language tokens identical", all(torch.equal(o0[k], o1[k]) for k in o0 if k not in ("observation.state",) and torch.is_tensor(o0[k])),
      "keys compared: " + ", ".join(sorted(k for k in o0 if torch.is_tensor(o0[k]) and k != "observation.state")))
n0 = next(s for s in pre0.steps if isinstance(s, NormalizerProcessorStep)); n1 = next(s for s in pre1.steps if isinstance(s, NormalizerProcessorStep))
diff = [(k, s) for k in n0._tensor_stats for s in n0._tensor_stats[k] if not torch.equal(n0._tensor_stats[k][s], n1._tensor_stats[k][s])]
check("(c) only observation.state std differs between the two normalisers", diff == [("observation.state", "std")], str(diff))
u0 = next(s for s in post0.steps if hasattr(s, "_tensor_stats")); u1 = next(s for s in post1.steps if hasattr(s, "_tensor_stats"))
check("(c) action un-normaliser identical", all(torch.equal(u0._tensor_stats[k][s], u1._tensor_stats[k][s]) for k in u0._tensor_stats for s in u0._tensor_stats[k]))

# ---- save as a checkpoint does, next to F10's weights; load with eval_smolvla.py's calls ---------------------------------------
out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
for f in ("config.json", "model.safetensors", "train_config.json"):
    if not (out / f).is_symlink(): (out / f).symlink_to(F10 / f)
pre1.save_pretrained(str(out)); post1.save_pretrained(str(out))
print("saved:", sorted(f.name for f in out.iterdir()))
def load(path):
    policy = SmolVLAPolicy.from_pretrained(str(path)); policy.to("cpu").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": "cpu"}})
    return policy, pre, post
policy, pre, post = load(out)
_, preF, postF = None, *make_pre_post_processors(policy.config, pretrained_path=str(F10), preprocessor_overrides={"device_processor": {"device": "cpu"}})
ne = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep)); nf = next(s for s in preF.steps if isinstance(s, NormalizerProcessorStep))
check("(b) reloaded normaliser: std of columns 14, 15 is inf", bool(torch.isinf(ne._tensor_stats["observation.state"]["std"][14:]).all()), str(ne._tensor_stats["observation.state"]["std"][12:].tolist()))
dd = [(k, s, float((nf._tensor_stats[k][s].reshape(-1).double() - ne._tensor_stats[k][s].reshape(-1).double()).abs().max()) if nf._tensor_stats[k][s].numel() == ne._tensor_stats[k][s].numel() else "size")
      for k in sorted(set(nf._tensor_stats) | set(ne._tensor_stats)) for s in sorted(set(nf._tensor_stats.get(k, {})) | set(ne._tensor_stats.get(k, {})))
      if (k, s) != ("observation.state", "std") and not (k in nf._tensor_stats and k in ne._tensor_stats and s in nf._tensor_stats[k] and s in ne._tensor_stats[k]
                                                         and torch.equal(nf._tensor_stats[k][s].reshape(-1), ne._tensor_stats[k][s].reshape(-1)))]
check("(c) reloaded normaliser: every other statistic equals F10's saved one (values)", not dd and torch.equal(nf._tensor_stats["observation.state"]["std"][:14], ne._tensor_stats["observation.state"]["std"][:14]), str(dd)[:400])
seen = []
h = policy.model.state_proj.register_forward_pre_hook(lambda m, i: seen.append(i[0].detach().clone()))
acts = []; arm_same = True
for raw in ([1.0, 1.0], [0.67, 1.0], [0.88, 1.0], [0.0, 0.0]):                       # open, normal hold, wide hold, closed on nothing (left finger column 15)
    s = st[40:41].clone(); s[0, 14], s[0, 15] = raw[1], raw[0]
    b = {"observation.state": s, "task": ["Pick up the alphabet soup and the tomato sauce, and put them in the basket."]}
    for k in RENAME: b[k] = torch.rand(1, 3, 480, 640, generator=torch.Generator().manual_seed(2))
    x = pre(b); xf = preF({**b, "observation.state": s.clone()})
    check(f"(a) evaluation: state columns 14, 15 after the saved pipeline, raw left opening {raw[0]}", float(x["observation.state"][:, 14:].abs().max()) == 0.0,
          f"hidden {x['observation.state'][0, 14:].tolist()} | F10's own pipeline {[round(v, 2) for v in xf['observation.state'][0, 14:].tolist()]}")
    arm_same &= bool(torch.equal(x["observation.state"][:, :14], xf["observation.state"][:, :14]))
    policy.reset(); torch.manual_seed(0)
    with torch.no_grad(): a = post(policy.select_action(x))
    acts.append(a)
h.remove()
check("(c) evaluation: the 14 arm state columns equal F10's pipeline", arm_same)
check("(b) select_action + un-normaliser ran with the eval calls on the saved folder", all(tuple(a.shape) == (1, 16) for a in acts), f"action shape {tuple(acts[0].shape)}")
check("(a) the tensor entering the model's state projection has 0 in columns 14, 15", all(float(t[..., 14:16].abs().max()) == 0.0 for t in seen), f"{len(seen)} calls, shape {tuple(seen[0].shape)}")
check("(a) the four finger readings give the same first action (the policy cannot see them)", all(float((a - acts[0]).abs().max()) == 0.0 for a in acts),
      "max difference " + ", ".join(f"{float((a - acts[0]).abs().max()):.1e}" for a in acts[1:]))
print("RESULT:", "ALL PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)
