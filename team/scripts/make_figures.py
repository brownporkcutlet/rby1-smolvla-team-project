"""Figures for the presentation, from the saved evaluation records only (CPU, read-only on the originals).

  nice -n 19 python ~/vla_lab_runs/submission/make_figures.py [1 2 ...]      -> ~/vla_lab_runs/submission/figures/*.png
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

RUNS = Path.home() / "vla_lab_runs"; SUB = RUNS / "submission"; FIG = SUB / "figures"; FIG.mkdir(parents=True, exist_ok=True)
LOGS = RUNS / "logs"; EXP = Path.home() / "datasets/vla_lab_exp"; DATA = Path.home() / "datasets/vla_lab"
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f:
        try: fm.fontManager.addfont(f)
        except Exception: pass
fam = next((n for n in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans CJK HK") if any(x.name == n for x in fm.fontManager.ttflist)), None)
if fam: plt.rcParams["font.family"] = fam
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C = {"base": "#8a8f98", "combo": "#1f6feb", "h2": "#2da44e", "h3": "#bf8700", "bad": "#cf222e", "ok": "#1f6feb", "n10": "#8250df", "grid": "#d0d7de"}
TASKS = [f"T{i}" for i in range(1, 11)]
RES = json.loads((SUB / "results/results.json").read_text())["conditions"]
J = "StorageFurniture136_Drawer001_joint"
STK = ["approach", "grasp", "transport", "place", "timeout"]; STK_KO = ["접근", "파지", "운반", "배치·조작", "시간 초과"]; STC = ["#57606a", "#cf222e", "#bf8700", "#8250df", "#0969da"]


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("wrote", FIG / name)


def per_task(c):
    m = [RES[c]["per_task"].get(T, {}).get("mean", np.nan) for T in TASKS]; s = [RES[c]["per_task"].get(T, {}).get("sd") for T in TASKS]
    n = [RES[c]["per_task"].get(T, {}).get("n_rounds", 0) for T in TASKS]
    return np.array(m, float), np.array([x if x is not None else 0 for x in s], float), n


def fig1():
    fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(10); w = 0.38
    for k, (c, lab, col) in enumerate((("baseline", "baseline (조교 오라클 시범)", C["base"]), ("combo", "최종 모델 (T4·T7 시범 변경)", C["combo"]))):
        m, s, n = per_task(c)
        ax.bar(x + (k - 0.5) * w, 2 * m, w, color=col, label=lab)
        has = np.array(n) >= 2
        if has.any(): ax.errorbar((x + (k - 0.5) * w)[has], (2 * m)[has], yerr=(2 * s)[has], fmt="none", ecolor="black", capsize=3, lw=1)
        for i in range(10):
            if not np.isnan(m[i]): ax.text(x[i] + (k - 0.5) * w, 2 * m[i] + 2 * s[i] + 1.5, f"{m[i]:.0f}" if n[i] == 1 else f"{m[i]:.1f}", ha="center", fontsize=8)
    nb = RES["baseline"]["complete_rounds"]; nc = RES["combo"]["complete_rounds"]
    def tot(cr): return "-" if not cr["n"] else (f"{cr['mean_percent']:.1f}%" + (f" ± {cr['sd_percent']:.1f}" if cr["sd_percent"] is not None else "") + f" ({cr['n']}회 평가)")
    ax.set_xticks(x, TASKS); ax.set_ylabel("성공률 (%)"); ax.set_ylim(0, 112); ax.legend(loc="upper left", ncol=2, frameon=False)
    ax.set_title(f"task별 성공률 (공개 seed 50회, 막대 위 숫자는 성공 횟수 평균)\n10개 task 평균: baseline {tot(nb)}, 최종 모델 {tot(nc)}", fontsize=10)
    ax.grid(axis="y", color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    rounds = max(max(per_task("baseline")[2]), max(per_task("combo")[2]))
    ax.text(1.0, -0.13, "오차 막대: 반복 평가의 표준편차 (2회 이상인 task만)" if rounds > 1 else "아직 평가 1회 (반복 평가 진행 중)", transform=ax.transAxes, ha="right", fontsize=8, color="#57606a")
    save(fig, "fig1_success_by_task.png")


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [4, 1]})
    def stages(c, tag):
        r = RES[c]["rounds"][tag]["tasks"]; return np.array([[r[T]["failure_stages"][k] if T in r else 0 for k in STK] for T in TASKS])
    A, B = stages("baseline", "eval_baseline_r1"), stages("combo", "eval_combo_r1")
    ax = axes[0]; x = np.arange(10); w = 0.38
    for k, (M, lab) in enumerate(((A, "baseline"), (B, "최종"))):
        bot = np.zeros(10)
        for j in range(5):
            ax.bar(x + (k - 0.5) * w, M[:, j], w, bottom=bot, color=STC[j], label=STK_KO[j] if k == 0 else None, edgecolor="white", lw=0.5); bot += M[:, j]
        for i in range(10): ax.text(x[i] + (k - 0.5) * w, bot[i] + 0.6, "B" if k == 0 else "F", ha="center", fontsize=7, color="#57606a")
    ax.set_xticks(x, TASKS); ax.set_ylabel("실패 횟수 (50회 중)"); ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=8); ax.set_ylim(0, 46)
    ax.set_title("task별 실패 단계 (B = baseline 1차, F = 최종 모델 1차)", fontsize=10)
    ax = axes[1]
    for k, (M, lab) in enumerate(((A, "baseline"), (B, "최종 모델"))):
        bot = 0
        for j in range(5):
            v = M[:, j].sum(); ax.bar(k, v, 0.6, bottom=bot, color=STC[j], edgecolor="white", lw=0.5)
            if v >= 8: ax.text(k, bot + v / 2, str(int(v)), ha="center", va="center", color="white", fontsize=9)
            bot += v
        ax.text(k, bot + 3, f"실패 {int(bot)}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["baseline", "최종 모델"]); ax.set_title("전체 (500회 중)", fontsize=10); ax.set_ylim(0, 250)
    save(fig, "fig2_failure_stages.png")


def t4_release(tag):
    out = []
    for f in sorted((RUNS / tag / "T4").glob("episode_seed*.npz")):
        z = np.load(f); a = z["actions"]; tr = [json.loads(x) for x in z["trace"]]
        q = np.array([r[J] for r in tr]); closed = a[:len(q), 15] < 0.5
        rel = [k for k in range(1, len(closed)) if closed[k - 1] and not closed[k]]      # every moment the hand lets go
        if not rel:
            out.append((bool(z["success"]), float(q.max()), float(q[-1]), -1)); continue
        j = max(rel, key=lambda k: q[k])                                                # the release at the largest opening
        out.append((bool(z["success"]), float(q[j]), float(q[-1]), j))
    return out


def demo_release(raw):
    sys.path.insert(0, str(RUNS / "scripts"))
    vals = []
    for line in (raw / "oracle_attempts.jsonl").read_text().splitlines():
        a = json.loads(line)
        if not a.get("saved"): continue
        ep = raw / a["raw"]; cmd = np.load(ep / "trajectory.npz")["teleop.command"]; q = []
        for l in (ep / "success_state.jsonl").open():
            d = json.loads(l)
            for art in d["articulations"].values():
                n = art["data"].get("joint_names", [])
                if J in n: q.append(art["data"]["joint_pos"][0][n.index(J)])
        q = np.array(q); op = cmd[:, 7] > 0.5; rel = [k for k in range(1, len(op)) if op[k] and not op[k - 1]]
        if rel: vals.append((float(q[min(rel[0], len(q) - 1)]), float(q[-1])))
    return np.array(vals)


def fig3():
    NEED = 0.5 * 0.2296
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sets = [("baseline 모델", "eval_baseline_r1", C["base"]), ("H2 모델 (T4 당김 0.20m)", "eval_t4pull20_r1", C["h2"]), ("최종 모델 (H2+H3)", "eval_combo_r1", C["combo"])]
    rng = np.random.default_rng(0); ylab = []
    for k, (lab, tag, col) in enumerate(sets):
        R = t4_release(tag); ok = np.array([r[0] for r in R]); q = np.array([r[1] for r in R]) * 100
        y = k + rng.uniform(-0.18, 0.18, len(q))
        ax.scatter(q[ok], y[ok], s=26, color=col, label="성공" if k == 0 else None, zorder=3)
        ax.scatter(q[~ok], y[~ok], s=30, facecolors="none", edgecolors=C["bad"], lw=1.3, label="실패" if k == 0 else None, zorder=3)
        ylab.append(f"{lab}\n성공 {ok.sum()}/50, 중앙값 {np.nanmedian(q):.1f}cm")
    d0 = demo_release(DATA / "T4/oracle_raw_meta"); d1 = demo_release(EXP / "T4_pull20/oracle_raw_meta")
    for k, d in ((0, d0), (1, d1), (2, d1)):
        ax.plot([np.median(d[:, 0]) * 100] * 2, [k - 0.32, k + 0.32], color="black", lw=2, zorder=4)
        ax.text(np.median(d[:, 0]) * 100, k + 0.36, f"시범 {np.median(d[:,0])*100:.1f}cm", ha="center", fontsize=8)
    ax.axvline(NEED * 100, color=C["bad"], ls="--", lw=1.2); ax.text(NEED * 100 + 0.15, 2.45, f"성공 기준 {NEED*100:.1f}cm", color=C["bad"], fontsize=9)
    ax.set_yticks(range(3), ylab); ax.set_xlabel("손이 손잡이를 놓는 순간의 서랍 열림 (cm)"); ax.set_ylim(-0.6, 2.7); ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"T4: 정책은 시범이 놓는 지점 근처에서 놓는다. 시범의 여유가 얇으면 기준 아래에서 놓게 된다\n(baseline 시범은 놓는 순간 {np.median(d0[:,0])*100:.1f}cm, 놓은 뒤 서랍이 조금 되돌아감)", fontsize=10)
    ax.grid(axis="x", color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig3_T4_release.png")


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})
    tags = [("baseline 모델", "eval_baseline_r1"), ("H3 모델", "eval_t7grasp55_r1"), ("최종 모델", "eval_combo_r1")]
    cls = [("full pull", "끝까지 당김", C["ok"]), ("slipped while commanded closed", "손잡이가 미끄러짐", C["bad"]), ("released early (short pull, no slip)", "일찍 놓음", C["h3"])]
    ax = axes[0]
    for k, (lab, tag) in enumerate(tags):
        d = [r for r in json.loads((RUNS / tag / "diagnosis/t7_deep.json").read_text()) if r["src"] != "demo"]; bot = 0
        for name, ko, col in cls:
            v = sum(r["pull_class"] == name for r in d); ax.bar(k, v, 0.6, bottom=bot, color=col, label=ko if k == 0 else None, edgecolor="white")
            if v >= 3: ax.text(k, bot + v / 2, str(v), ha="center", va="center", color="white", fontsize=10)
            bot += v
        ax.text(k, 51, f"성공 {sum(r['src']=='ok' for r in d)}/50", ha="center", fontsize=9)
    ax.set_xticks(range(3), [t[0] for t in tags]); ax.set_ylabel("episode 수 (50회)"); ax.set_ylim(0, 58); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("T7: 첫 서랍 당김의 결과", fontsize=10)
    ax = axes[1]
    for lab, tag, mk in (("baseline 모델", "eval_baseline_r1", "o"), ("H3 모델", "eval_t7grasp55_r1", "^")):
        d = [r for r in json.loads((RUNS / tag / "diagnosis/t7_deep.json").read_text()) if r["src"] != "demo" and r.get("err_y") is not None]
        for name, ko, col in cls:
            p = [(100 * r["err_y"], 100 * r["err_z"]) for r in d if r["pull_class"] == name]
            if p: ax.scatter(*zip(*p), s=30, marker=mk, color=col, alpha=0.85, label=f"{lab}: {ko} ({len(p)})")
    ax.axvline(2.2, color="#57606a", ls="--", lw=1); ax.text(2.3, 2.4, "y = +2.2cm", fontsize=8, color="#57606a")
    ax.axvspan(-5, 1.5, color="#cf222e", alpha=0.06); ax.axvspan(3.0, 6.5, color="#1f6feb", alpha=0.06)
    ax.text(-4.8, -2.2, "손가락이 받침에 걸리는 구역 (오라클 탐침)", fontsize=8, color=C["bad"]); ax.text(3.1, 3.25, "걸리지 않는 구역", fontsize=8, color=C["ok"])
    ax.set_xlabel("잡는 순간 손 위치: 손잡이 중심에서 좌우 (cm)"); ax.set_ylabel("손잡이 중심에서 높이 (cm)"); ax.set_xlim(-5, 6.6); ax.set_ylim(-2.4, 3.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title("잡는 위치가 +2.2cm 보다 왼쪽이면 버티고, 아니면 미끄러진다", fontsize=10); ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    save(fig, "fig4_T7_first_pull.png")


def fig5():
    fig, ax = plt.subplots(figsize=(8.5, 4)); b = RES["baseline"]["rounds"]["eval_baseline_r1"]["tasks"]; n = RES["n10"]["rounds"]["eval_n10_r1"]["tasks"]
    ts = [T for T in TASKS if T in n]; x = np.arange(len(ts)); w = 0.38
    vb = [b[T]["successes"] for T in ts]; vn = [n[T]["successes"] for T in ts]
    ax.bar(x - w / 2, vb, w, color=C["base"], label="재계획 주기 50 (기본)"); ax.bar(x + w / 2, vn, w, color=C["n10"], label="재계획 주기 10 (H1)")
    for i in range(len(ts)):
        ax.text(x[i] - w / 2, vb[i] + 0.7, str(vb[i]), ha="center", fontsize=8); ax.text(x[i] + w / 2, vn[i] + 0.7, str(vn[i]), ha="center", fontsize=8)
    tgt = [T for T in ("T1", "T2", "T3", "T9", "T10") if T in n]
    ax.set_xticks(x, [T + ("*" if T in tgt else "") for T in ts]); ax.set_ylabel("성공 횟수 (50회 중)"); ax.set_ylim(0, 56); ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_title(f"H1 (기각): 더 자주 다시 계획해도 파지가 좋아지지 않는다\n대상 5개 task(*) 합계 {sum(b[T]['successes'] for T in tgt)} → {sum(n[T]['successes'] for T in tgt)}회, 같은 모델·같은 seed", fontsize=10)
    ax.grid(axis="y", color=C["grid"], lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig5_H1_replan.png")


def fig6():
    OT = LOGS / "offline_tracking"; fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.42})
    for ax, k, name in ((axes[0], 0, "앞뒤 x"), (axes[1], 1, "좌우 y")):
        for s, lab, col, mk in (("T3_base50", "학습에 쓴 시범 50개", C["combo"], "o"), ("T3_extra50", "못 본 시범 50개", C["h3"], "^")):
            rec = json.loads((OT / f"set_{s}.json").read_text()); pr = json.loads((OT / f"pred_base_25K_{s}.json").read_text())
            o = np.array([r["obj"][k] for r in rec]) * 100; g = np.array([np.mean([q[k] for q in p["samples"]]) for p in pr]) * 100
            a, b = np.polyfit(o, g, 1); xs = np.array([o.min(), o.max()])
            ax.scatter(o, g, s=18, color=col, marker=mk, alpha=0.8, label=f"{lab}: 기울기 {a:.2f}"); ax.plot(xs, a * xs + b, color=col, lw=1.5)
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], color="black", ls=":", lw=1, label="완전히 따라감 (기울기 1)")
        ax.set_xlabel(f"케첩 병의 실제 위치 {name} (cm)"); ax.set_ylabel(f"모델이 첫 예측에서 잡으려는 위치 {name} (cm)"); ax.legend(frameon=False, fontsize=8); ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"T3 {name}: 첫 화면만 보고 예측한 잡는 위치", fontsize=10); ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax = axes[2]; rows = {}
    for line in (LOGS / "probe_tables.txt").read_text().splitlines():
        m = re.match(r"\| (.+?) \| (\d+) \| ([\d.]+) / ([+-][\d.]+) \| ([\d.]+) / ([+-][\d.]+) \|", line)
        if m: rows[m.group(1)] = (float(m.group(3)), float(m.group(5)))
    keys = [("pixels 32x32, camera1", "픽셀, 정면"), ("pixels 32x32, camera2", "픽셀, 왼손목"), ("encoder output, all 64 tokens, camera1", "시각 특징, 정면"),
            ("encoder output, all 64 tokens, camera2", "시각 특징, 왼손목"), ("encoder output, all 64 tokens, camera3", "시각 특징, 오른손목"), ("VLM layer 15 values, all 64 tokens, camera2", "행동 부분에 넘어가는 값\n(VLM 15층), 왼손목")]
    y = np.arange(len(keys)); ex = [rows[k][0] for k, _ in keys]; ey = [rows[k][1] for k, _ in keys]
    ax.barh(y - 0.2, ex, 0.38, color="#57606a", label="병 x"); ax.barh(y + 0.2, ey, 0.38, color=C["combo"], label="병 y")
    ax.axvline(2.1, color=C["bad"], ls="--", lw=1); ax.text(2.12, -0.75, "병 위치 자체의\n표준편차 약 2.1cm", fontsize=7.5, color=C["bad"], va="top")
    ax.set_yticks(y, [k[1] for k in keys], fontsize=8); ax.invert_yaxis(); ax.set_xlabel("못 본 episode에서 병 위치를 읽어낸 오차 (cm, 선형 탐침)"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("같은 첫 화면의 고정된 특징에는 위치가 들어 있다", fontsize=10); ax.set_xlim(0, 2.7)
    save(fig, "fig6_position_tracking_and_probe.png")


def fig7():
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    P = []
    for m in ("map1", "map2"):
        P += [json.loads(l) for l in (EXP / "T10_grasp_probe" / m / "summary.jsonl").read_text().splitlines()]
    P = [r for r in P if abs(r.get("depth", 0.03) - 0.03) < 1e-9]
    for ax, axis, title in ((axes[0], "x", "T10 기존 방향 (손가락이 앞뒤로 닫힘)"), (axes[1], "y", "T10 새 방향 (H4: 좌우로 닫힘)")):
        for r in [r for r in P if r["axis"] == axis]:
            n = int(r["alphabet_soup"]["lifted"]) + int(r["tomato_sauce"]["lifted"])
            ax.scatter(100 * r["dy"], 100 * r["dx"], s=260, color={2: C["ok"], 1: "#f2cc60", 0: "white"}[n], edgecolors={2: C["ok"], 1: C["h3"], 0: C["bad"]}[n], lw=1.6, zorder=3)
            ax.text(100 * r["dy"], 100 * r["dx"], f"{n}/2", ha="center", va="center", fontsize=8, color="white" if n == 2 else "black", zorder=4)
        ax.set_xlim(-3.9, 3.9); ax.set_ylim(-3.9, 3.9); ax.set_xlabel("잡는 점 좌우 어긋남 y (cm)"); ax.set_ylabel("앞뒤 어긋남 x (cm)"); ax.set_title(title, fontsize=9.5); ax.grid(color=C["grid"], lw=0.5); ax.set_aspect("equal")
    axes[0].text(-3.7, -3.75, "숫자: 두 캔 중 들린 개수", fontsize=7.5, color="#57606a")
    Q = [json.loads(l) for l in (EXP / "T2_rim_probe/map1/summary.jsonl").read_text().splitlines()]
    for ax, d, title in ((axes[2], 0.003, "T2 무는 깊이 3mm (기존)"), (axes[3], 0.012, "T2 무는 깊이 12mm (H6)")):
        for r in [r for r in Q if abs(r["depth"] - d) < 1e-9]:
            ok = r.get("held_to_end")
            ax.scatter(100 * r["dx"], 100 * r["dz"], s=260, color=C["ok"] if ok else "white", edgecolors=C["ok"] if ok else C["bad"], lw=1.6, zorder=3)
            ax.text(100 * r["dx"], 100 * r["dz"], "유지" if ok else "놓침", ha="center", va="center", fontsize=7, color="white" if ok else C["bad"], zorder=4)
        n = sum(bool(r.get("held_to_end")) for r in Q if abs(r["depth"] - d) < 1e-9)
        ax.set_xlim(-2.8, 2.8); ax.set_ylim(-1.5, 1.5); ax.set_xlabel("테두리를 가로질러 어긋남 (cm, 음수 = 로봇 쪽)"); ax.set_ylabel("높이 어긋남 (cm)"); ax.set_title(f"{title}: {n}/9 유지", fontsize=9.5); ax.grid(color=C["grid"], lw=0.5)
    fig.suptitle("오라클 허용 폭 탐침 (seed 0): 잡는 방식을 바꾼 두 가설은 기존 방식이 이미 더 넓어서 수집 전에 중단", fontsize=10.5, y=1.02)
    save(fig, "fig7_tolerance_maps_H4_H6.png")


def fig8():
    rows = []
    for d in ("row1_dz0", "row2", "row3_dy055"):
        for l in (EXP / "T7_grasp_probe" / d / "summary.jsonl").read_text().splitlines():
            r = json.loads(l)
            if abs(r["dz"]) < 1e-9 and r.get("err_commanded"): rows.append(r)
    seen = {}; [seen.setdefault(round(r["dy"], 4), r) for r in rows]; rows = sorted(seen.values(), key=lambda r: r["dy"])
    cy = np.array([r["err_commanded"][1] for r in rows]) * 100; ay = np.array([r["err_actual"][1] for r in rows]) * 100; az = np.array([r["err_actual"][2] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axvspan(-6.5, 1.5, color="#cf222e", alpha=0.07); ax.axvspan(3.0, 7, color="#1f6feb", alpha=0.07)
    ax.plot(cy, np.abs(ay - cy), "o-", color=C["bad"], label="좌우: |실제 - 명령| (cm)"); ax.plot(cy, az, "s-", color=C["h3"], label="높이: 손이 손잡이보다 뜬 양 (cm)")
    d = [r for r in json.loads((RUNS / "eval_baseline_r1/diagnosis/t7_deep.json").read_text()) if r["src"] != "demo" and r.get("err_y") is not None]
    hold = [100 * r["err_y"] for r in d if r["pull_class"] == "full pull"]; slip = [100 * r["err_y"] for r in d if r["pull_class"] != "full pull"]
    ax.plot(slip, np.full(len(slip), -0.35), "|", color=C["bad"], ms=12, mew=1.5, label=f"baseline 정책이 잡은 위치: 미끄러짐 ({len(slip)})"); ax.plot(hold, np.full(len(hold), -0.6), "|", color=C["ok"], ms=12, mew=1.5, label=f"baseline 정책: 끝까지 당김 ({len(hold)})")
    ax.annotate("조교 오라클\n(명령 -1.0cm)", (-1.0, 1.45), (-3.6, 2.15), arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=8)
    ax.annotate("H3·최종 모델의 시범\n(명령 +4.5cm)", (4.5, 0.02), (4.7, 1.0), arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=8)
    ax.text(-6.3, 2.45, "손가락이 손잡이 받침에 걸리는 구역: 목표에 못 미치고 손이 뜬다", fontsize=8.5, color=C["bad"]); ax.text(3.1, 2.45, "걸리지 않는 구역", fontsize=8.5, color=C["ok"])
    ax.set_xlabel("오라클에 명령한 잡는 위치: 손잡이 중심에서 좌우 (cm)"); ax.set_ylabel("cm"); ax.set_xlim(-6.5, 7); ax.set_ylim(-0.85, 2.7); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("T7 손잡이 잡는 위치 지도 (오라클 탐침, seed 0): 조교 오라클의 잡는 점은 걸리는 구역 안에 있다", fontsize=10); ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    save(fig, "fig8_T7_grasp_map.png")


F = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "8": fig8}
for k in (sys.argv[1:] or list(F)):
    try:
        F[k]()
    except Exception as e:
        import traceback; print(f"FIGURE {k} FAILED: {e}"); traceback.print_exc()
print("font:", fam)
