"""Diagnostic training wrapper = vla_lab/scripts/train_smolvla.py (VRAM cap + lerobot-train) plus ONE optional switch.

  python train_screen.py --max-vram-gb 7.0 -- <lerobot-train arguments>

FK_LOSS_WEIGHT=<lambda> FK_TABLE_FILE=<npz from fk_table.py>          (F1)
    adds lambda * (mean squared hand-position error, m^2) to the flow-matching loss; see install_fk_loss.
GRASP_LOSS_WEIGHT=<w> GRASP_WINDOW_FILE=<npz from grasp_window.py>   (S1)
    multiplies the per-step flow-matching loss by w for target actions whose dataset frame is inside a grasp window
    and by 1 elsewhere (no re-normalisation). Unset or 1: nothing is patched, the code path is lerobot's own.
HIDE_STATE_DIMS=<i,j,...>                                             (F15)
    the listed columns of observation.state reach the policy as 0: their standard deviation in the normaliser that is
    saved with the model is set to infinity, so training and the unchanged evaluation code both see (x - mean) / inf = 0. Unset: off.
UNFREEZE_VISION_LAST=<k>                                              (prepared, not used by any trained model yet)
    with the vision encoder frozen as in every model so far (freeze_vision_encoder=true), the last k transformer layers of the
    vision encoder and its final layer norm are made trainable again. Unset or 0: off.
Nothing in lerobot or in the lab repository is modified; the switches wrap methods at run time.
"""
import argparse, atexit, os, sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--max-vram-gb", type=float, default=7.0)
a, rest = p.parse_known_args()
rest = rest[1:] if rest and rest[0] == "--" else rest

import torch

if torch.cuda.is_available():                                 # (the CPU-only checks import this file for its switches)
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = min(1.0, a.max_vram_gb * 1024 ** 3 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(f"VRAM cap: {a.max_vram_gb} GB of {total / 1024 ** 3:.1f} GB (fraction {fraction:.3f})", flush=True)

    @atexit.register
    def report():
        print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB, "
              f"allocated {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB", flush=True)


def install_grasp_weight(weight, window_file):
    """Wrap SmolVLAPolicy.forward (reads batch['index']) and VLAFlowMatching.forward (scales the per-step loss)."""
    import numpy as np
    from lerobot.policies.smolvla import modeling_smolvla as M
    z = np.load(window_file); WIN = torch.from_numpy(z["win"]); EP_END = torch.from_numpy(z["ep_end"])
    inner0 = getattr(M, "_ts_inner0", M.VLAFlowMatching.forward); outer0 = getattr(M, "_ts_outer0", M.SmolVLAPolicy.forward)
    M._ts_inner0, M._ts_outer0 = inner0, outer0                 # always wrap lerobot's own methods, also when installed twice

    def inner(self, *args, **kw):
        losses = inner0(self, *args, **kw)                       # [batch, chunk, max_action_dim]
        w = getattr(self, "_grasp_w", None)
        if w is not None:
            losses = losses * w.to(device=losses.device, dtype=losses.dtype)[:, :, None]
            self._grasp_w = None
        return losses

    def outer(self, batch, *args, **kw):
        idx = batch["index"].detach().long().cpu().reshape(-1)
        tgt = torch.minimum(idx[:, None] + torch.arange(self.config.chunk_size)[None], EP_END[idx][:, None])   # frame of each target step
        self.model._grasp_w = 1.0 + (weight - 1.0) * WIN[tgt].float()
        return outer0(self, batch, *args, **kw)

    M.VLAFlowMatching.forward, M.SmolVLAPolicy.forward = inner, outer
    print(f"GRASP LOSS WEIGHT {weight} installed: {int(WIN.sum())} of {len(WIN)} frames in a window ({window_file})", flush=True)


def install_fk_loss(weight, table_file):
    """F1: loss = lerobot's flow-matching loss + weight * mean squared hand-position error (m^2).
    The velocity error (v_t - u_t, normalised action units) of the 14 arm dimensions is un-normalised with the dataset's
    action standard deviation and mapped to the two hands' TCP position error with the position Jacobians of the TARGET
    joint values (table from fk_table.py, indexed with batch['index']). Grippers and padded dimensions are not in the term.
    Only the training loss changes: model, inference and evaluation code are untouched. weight 0 = lerobot's own loss values."""
    import numpy as np
    from lerobot.policies.smolvla import modeling_smolvla as M
    z = np.load(table_file); JT = torch.from_numpy(z["J"]); EP_END = torch.from_numpy(z["ep_end"]); STD = torch.from_numpy(z["std14"])
    inner0 = getattr(M, "_ts_inner0", M.VLAFlowMatching.forward); outer0 = getattr(M, "_ts_outer0", M.SmolVLAPolicy.forward)
    M._ts_inner0, M._ts_outer0 = inner0, outer0
    stat = {"n": 0, "base": 0.0, "fk": 0.0}
    M._fk_stat = stat

    def inner(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
        if noise is None:                                        # same order of random draws as lerobot's forward
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        cap = {}
        h = self.action_out_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("v", o))
        try:
            losses = inner0(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)   # [batch, chunk, max_action_dim]
        finally:
            h.remove()
        J = getattr(self, "_fk_J", None)
        if J is not None:
            self._fk_J = None
            d = cap["v"] - (noise - actions)                     # velocity error, normalised action units
            B, K = d.shape[:2]
            dq = (d[:, :, :14] * STD.to(d.device, d.dtype)).reshape(B, K, 2, 7)                              # rad
            e = torch.einsum("bkhij,bkhj->bkhi", J.to(d.device, d.dtype), dq)                                # m, [batch, chunk, hand, 3]
            fk = (e ** 2).mean(dim=(2, 3))                       # [batch, chunk]
            stat["n"] += 1; stat["base"] += float(losses.detach().mean()); stat["fk"] += float(fk.detach().mean())
            if stat["n"] % 500 == 0:
                print(f"FK-LOSS calls {stat['n']}: mean flow loss {stat['base'] / 500:.5f}, mean hand-position term {stat['fk'] / 500:.3e} m^2 (x{weight:g} = {weight * stat['fk'] / 500:.5f})", flush=True)
                stat["base"] = stat["fk"] = 0.0
            self._fk_last = fk.detach()
            if weight != 0.0:
                losses = losses + weight * fk[:, :, None]        # the same amount on every dimension: the mean rises by weight * mean(fk)
        return losses

    def outer(self, batch, *args, **kw):
        idx = batch["index"].detach().long().cpu().reshape(-1)
        tgt = torch.minimum(idx[:, None] + torch.arange(self.config.chunk_size)[None], EP_END[idx][:, None])   # frame of each target step
        self.model._fk_J = JT[tgt]                               # [batch, chunk, hand, 3, 7]
        return outer0(self, batch, *args, **kw)

    M.VLAFlowMatching.forward, M.SmolVLAPolicy.forward = inner, outer
    print(f"FK LOSS WEIGHT {weight} installed: {tuple(JT.shape)} Jacobians ({table_file})", flush=True)


def hide_state_dims(pre, dims, big=float("inf")):
    """F15: set the standard deviation of the listed observation.state columns to `big` in the pipeline's normaliser step.
    The normaliser is saved inside pretrained_model and is what eval_smolvla.py loads, so no evaluation code changes."""
    import numpy as np
    from lerobot.processor.normalize_processor import NormalizerProcessorStep
    done = 0
    for step in pre.steps:
        if isinstance(step, NormalizerProcessorStep) and "observation.state" in (step.stats or {}):
            st = dict(step.stats["observation.state"])
            std = np.array(st["std"], dtype=np.float64).copy(); std[list(dims)] = big; st["std"] = std
            step.stats = {**step.stats, "observation.state": st}          # a new dict: the dataset's own statistics stay as they are
            t = step._tensor_stats["observation.state"]["std"].clone(); t[list(dims)] = big
            step._tensor_stats["observation.state"]["std"] = t           # only this one tensor changes; every other statistic is untouched
            done += 1
    if done != 1:
        raise RuntimeError(f"HIDE_STATE_DIMS: expected one normaliser step with observation.state, found {done}")
    return pre


def install_hide_state(dims):
    from lerobot.scripts import lerobot_train as T
    make0 = getattr(T, "_ts_make0", T.make_pre_post_processors); T._ts_make0 = make0

    def make(*args, **kw):
        pre, post = make0(*args, **kw)
        hide_state_dims(pre, dims)
        print(f"HIDE STATE DIMS {list(dims)} installed: the policy sees 0 in these observation.state columns (std = inf in the saved normaliser)", flush=True)
        return pre, post

    T.make_pre_post_processors = make


def install_unfreeze_vision_last(k):
    """Make the last k layers of the (otherwise frozen) vision encoder trainable. Earlier layers keep requires_grad=False, so
    autograd stores activations only from layer -k on. Only which parameters receive gradients changes; inference code is untouched."""
    from lerobot.policies.smolvla import smolvlm_with_expert as V
    C = V.SmolVLMWithExpertModel
    set0 = getattr(V, "_ts_set0", C.set_requires_grad); V._ts_set0 = set0

    def set_requires_grad(self):
        set0(self)
        if not self.freeze_vision_encoder:
            raise RuntimeError("UNFREEZE_VISION_LAST is meant for freeze_vision_encoder=true")
        vm = self.get_vlm_model().vision_model
        layers = list(vm.encoder.layers)
        if not 0 < k <= len(layers):
            raise RuntimeError(f"UNFREEZE_VISION_LAST={k}: the vision encoder has {len(layers)} layers")
        n = 0
        for m in [*layers[-k:], vm.post_layernorm]:
            for q in m.parameters():
                q.requires_grad = True; n += q.numel()
        print(f"UNFREEZE VISION LAST {k} installed: {n} vision parameters trainable (layers {len(layers) - k}..{len(layers) - 1} of {len(layers)} + post_layernorm)", flush=True)

    C.set_requires_grad = set_requires_grad


W = float(os.environ.get("GRASP_LOSS_WEIGHT", "1"))
if "FK_LOSS_WEIGHT" in os.environ:
    install_fk_loss(float(os.environ["FK_LOSS_WEIGHT"]), os.environ["FK_TABLE_FILE"])
if W != 1.0:
    install_grasp_weight(W, os.environ["GRASP_WINDOW_FILE"])
if int(os.environ.get("UNFREEZE_VISION_LAST", "0") or 0) > 0:
    install_unfreeze_vision_last(int(os.environ["UNFREEZE_VISION_LAST"]))
if os.environ.get("HIDE_STATE_DIMS", "").strip():
    install_hide_state([int(x) for x in os.environ["HIDE_STATE_DIMS"].split(",") if x.strip()])

if __name__ == "__main__":
    sys.argv = ["lerobot-train", *rest]
    from lerobot.scripts.lerobot_train import main  # noqa: E402
    main()
