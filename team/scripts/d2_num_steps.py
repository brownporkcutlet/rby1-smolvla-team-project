"""C2 (offline, weights untouched, lerobot untouched): how much of the first predicted chunk's hand position comes from the
initial flow-matching noise, and what a scaled-down initial noise (tau) does.  Final model, T3 unseen layouts (T3_extra50).
For every scene (first frame of a demonstration, the evaluation's pre-processing): 16 fixed noise samples, tau in 1, 0.5, 0.25, 0
(noise passed as an argument: policy.predict_action_chunk(batch, noise=tau * noise)).  Hand x, y at the first predicted close.
Extra (mine): the same action noise with tiny pixel noise added to the three images (sd 1/255, 2/255; 4 draws) = how much
an imperceptible change of the observation moves the hand (the evaluation repeats the action noise per seed, not the pixels).
  python c2_noise.py run ; python c2_noise.py table > ../logs/c2_noise.md
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
EXP = Path.home() / "datasets/vla_lab_exp"
os.environ["OT_SETS"] = f"T3_unseen={EXP}/T3_extra50/oracle|{EXP}/T3_extra50/oracle_raw_meta|T3|ketchup|left"
sys.path.insert(0, str(Path(__file__).parent))
import offline_tracking as ot
import diagnose_grasp as dg
RUNS = Path.home() / "vla_lab_runs"; OUT = RUNS / "logs/d2_num_steps"; CK = RUNS / "smolvla_t4pull20_t7grasp55/checkpoints/last/pretrained_model"
NS = 16; TAUS = [10, 20, 50]; PIX = []; NAME = "T3_unseen"; HAND = "left"   # here "tau" = num_steps (noise scale stays 1)
IMG = ("observation.images.front", "observation.images.right", "observation.images.left")


def run():
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(2); OUT.mkdir(parents=True, exist_ok=True)
    recs = ot.load_set(NAME); ds = LeRobotDataset(repo_id=f"local/{NAME}", root=ot.SETS[NAME][0])
    policy = SmolVLAPolicy.from_pretrained(str(CK)); policy.to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(CK), preprocessor_overrides={"device_processor": {"device": "cuda"}})
    cs, md = policy.config.chunk_size, policy.config.max_action_dim
    noise = torch.randn(NS, cs, md, generator=torch.Generator(device="cpu").manual_seed(1000)).to("cuda")   # first 5 = the 5 samples of offline_tracking.py
    gp = torch.Generator(device="cpu").manual_seed(2000)

    def chunk(o, nz, n):
        batch = {k: (v[None].repeat(n, *([1] * v.dim())) if k != "task" else [v] * n) for k, v in o.items()}
        policy.reset()
        with torch.inference_mode():
            c = policy.predict_action_chunk(pre(batch), noise=nz.clone())
            return post(c.reshape(n * cs, -1)).float().cpu().numpy().reshape(n, cs, -1)

    out = []; t0 = time.monotonic()
    for r in recs:
        it = ds[r["index0"]]
        o = {k: it[k].clone() for k in ("observation.state",) + IMG} | {"task": it["task"]}
        rec = dict(episode=r["episode"], seed=r["seed"], obj=r["obj"], demo_close=r["demo_full"][4], tau={}, pix={})
        for tau in TAUS:
            n = NS
            policy.config.num_steps = int(tau); assert policy.model.config.num_steps == int(tau)
            act = chunk(o, noise[:n], n)
            rec["tau"][str(tau)] = dict(samples=[ot.decode(act[s], HAND, r["demo_full"][4]) for s in range(n)],
                                        qmin=act[:, :, :14].min(axis=(0, 1)).tolist(), qmax=act[:, :, :14].max(axis=(0, 1)).tolist(),
                                        max_step=float(np.abs(np.diff(act[:, :, :14], axis=1)).max()), grip_min=float(act[:, :, 14:16].min()), grip_max=float(act[:, :, 14:16].max()))
        for sd in PIX:
            S = []
            for _ in range(4):
                o2 = dict(o)
                for k in IMG:
                    o2[k] = (o[k] + sd * torch.randn(o[k].shape, generator=gp)).clamp(0, 1)
                S.append(ot.decode(chunk(o2, noise[:1], 1)[0], HAND, r["demo_full"][4]))
            rec["pix"][f"{sd:.5f}"] = S
        out.append(rec)
    (OUT / "pred.json").write_text(json.dumps(out))
    print(f"done in {time.monotonic() - t0:.0f} s, torch peak {torch.cuda.max_memory_allocated() // 2**20} MiB, scenes {len(out)}", flush=True)


def table():
    D = json.loads((OUT / "pred.json").read_text()); rng = np.random.default_rng(0)
    obj = np.array([d["obj"][:2] for d in D])
    # demonstrations' own joint range and step size (all 50 unseen demonstrations), as the yardstick for "odd" trajectories
    print(f"# C2: 초기 잡음과 첫 예측의 손 위치 (결합 모델 25K, T3 못 본 배치 {len(D)}개 장면, 잡음 {NS}개)\n")
    print("| τ (초기 잡음 배율) | 장면 안 표준편차 x / y (cm) | 표본별 병 대비 수평 오차: 중앙값 (cm) | 표본별 2.5cm 안 (50회로 환산) | 장면 평균 예측의 오차: 중앙값 / 2.5cm 안 | 기울기 x [95%] | 기울기 y [95%] | 닫기 예측 step: 중앙값 [10~90%], 닫기가 있는 chunk | 관절 목표 한 step 최대 변화 (rad) |\n|---|---|---|---|---|---|---|---|---|")
    base_mean = None
    for tau in TAUS:
        P = [np.array(d["tau"][str(tau)]["samples"]) for d in D]          # per scene [n, 6]
        within = np.array([p[:, :2].std(axis=0) for p in P]) * 100
        err = np.concatenate([np.linalg.norm(p[:, :2] - o, axis=1) for p, o in zip(P, obj)]) * 100
        mean = np.array([p[:, :2].mean(axis=0) for p in P]); me = np.linalg.norm(mean - obj, axis=1) * 100
        sl = []
        for ax in (0, 1):
            a = np.polyfit(obj[:, ax], mean[:, ax], 1)[0]; bs = []
            for _ in range(2000):
                k = rng.integers(0, len(obj), len(obj)); bs.append(np.polyfit(obj[k, ax], mean[k, ax], 1)[0])
            sl.append(f"{a:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
        steps = np.concatenate([p[:, 4][p[:, 5] > 0.5] for p in P]); nfound = int(sum((p[:, 5] > 0.5).sum() for p in P)); ntot = sum(len(p) for p in P)
        ms = max(d["tau"][str(tau)]["max_step"] for d in D)
        print(f"| {tau:g} | {np.sqrt((within[:, 0] ** 2).mean()):.2f} / {np.sqrt((within[:, 1] ** 2).mean()):.2f} | {np.median(err):.2f} | {50 * (err < 2.5).mean():.1f} | {np.median(me):.2f} / {(me < 2.5).sum()} | {sl[0]} | {sl[1]} | "
              f"{np.median(steps):.0f} [{np.percentile(steps, 10):.0f}~{np.percentile(steps, 90):.0f}], {nfound}/{ntot} | {ms:.3f} |")
        if tau == 1.0: base_mean = mean
        if tau == 0.0:
            print(f"\nτ=0 의 예측과 τ=1 의 16개 평균 사이 거리: 중앙값 {100 * np.median(np.linalg.norm(mean - base_mean, axis=1)):.2f}cm (같은 장면).")
    q1 = np.array([[d["tau"]["1.0"]["qmin"], d["tau"]["1.0"]["qmax"]] for d in D]); q0 = np.array([[d["tau"]["0.0"]["qmin"], d["tau"]["0.0"]["qmax"]] for d in D])
    print(f"τ=0 관절 목표 범위: 14개 관절 모두 τ=1 표본들이 지나간 범위 안에서 최대 {max(0.0, float((q1[:, 0].min(0) - q0[:, 0].min(0)).max()), float((q0[:, 1].max(0) - q1[:, 1].max(0)).max())):.3f} rad 벗어남. 그리퍼 명령 범위 τ=0: {min(d['tau']['0.0']['grip_min'] for d in D):.2f}~{max(d['tau']['0.0']['grip_max'] for d in D):.2f}.")
    # decomposition at tau = 1
    P = [np.array(d["tau"]["1.0"]["samples"]) for d in D]
    mean = np.array([p[:, :2].mean(axis=0) for p in P]); bias = (mean - obj) * 100; within = np.array([p[:, :2].std(axis=0) for p in P]) * 100
    print(f"\n## τ=1 에서 오차의 분해 (cm)\n\n| 축 | 장면마다 정해지는 쏠림 (장면 평균 예측 − 병)의 표준편차 | 그 평균 | 잡음이 만드는 장면 안 표준편차 (RMS) | 병 위치 표준편차 |\n|---|---|---|---|---|")
    for ax, an in ((0, "x"), (1, "y")):
        print(f"| {an} | {bias[:, ax].std():.2f} | {bias[:, ax].mean():+.2f} | {np.sqrt((within[:, ax] ** 2).mean()):.2f} | {100 * obj[:, ax].std():.2f} |")
    print("\n## 영상에 아주 작은 화소 잡음을 더했을 때 (행동 잡음은 같은 표본 1개로 고정, 장면당 4번)\n\n| 화소 잡음 표준편차 | 손 위치의 장면 안 표준편차 x / y (cm) | 원래 영상의 예측에서 벗어난 거리: 중앙값 [10~90%] (cm) |\n|---|---|---|")
    for sd in PIX:
        k = f"{sd:.5f}"; S = [np.array(d["pix"][k])[:, :2] for d in D]; ref = [np.array(d["tau"]["1.0"]["samples"])[0, :2] for d in D]
        w = np.array([s.std(axis=0) for s in S]) * 100; dist = np.concatenate([np.linalg.norm(s - r, axis=1) for s, r in zip(S, ref)]) * 100
        print(f"| {sd * 255:.0f}/255 | {np.sqrt((w[:, 0] ** 2).mean()):.2f} / {np.sqrt((w[:, 1] ** 2).mean()):.2f} | {np.median(dist):.2f} [{np.percentile(dist, 10):.2f}~{np.percentile(dist, 90):.2f}] |")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
