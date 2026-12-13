"""Why is the hand 2-5 cm off when the gripper closes? Read-only analysis of saved evaluation episodes and demonstrations.

  nice -n 19 python diagnose_grasp.py            writes ~/vla_lab_runs/logs/grasp_diagnosis.md (+ .json)

For every grasp target it compares demonstrations / successful / grasp-failed evaluation episodes at the step where
the gripper closes on the object:
  - position of the hand relative to the object (robot frame: x forward = approach axis for these grasps, y left, z up),
  - which point of the demonstrated approach path that position is closest to (time lag tau, steps) and how far
    off the path it is (residual),
  - approach speed just before closing,
  - commanded hand position (FK of the commanded joint targets) vs actual hand position,
  - how the hand position at closing follows the object position over episodes (regression slope).
Object position: the centre recorded by the evaluation (AABB centre); for demonstrations the sampled layout centre
(same definition) or, where the object is not in the layout, its centre of mass.
"""
import collections, json, os, statistics as st, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "vla_lab/scripts"))
import failure_analysis as fa  # noqa: E402
import pinocchio as pin  # noqa: E402
from kinematics import build_rby  # noqa: E402

RUNS = Path.home() / "vla_lab_runs"; DATA = Path.home() / "datasets/vla_lab"; EXP = Path.home() / "datasets/vla_lab_exp"
# label, task, object, which close ("first" | "nearest"), evaluation folder, demonstration folder
TARGETS = [
    ("T3 케첩", "T3", "ketchup", "first", RUNS / "eval_baseline_r1", DATA / "T3"),
    ("T10 수프 캔 (첫 물체)", "T10", "alphabet_soup", "first", RUNS / "eval_baseline_r1", DATA / "T10"),
    ("T10 토마토 소스 (둘째 물체)", "T10", "tomato_sauce", "nearest", RUNS / "eval_baseline_r1", DATA / "T10"),
    ("T1 그릇", "T1", "bowl", "first", RUNS / "eval_baseline_r1", DATA / "T1"),
    ("T2 그릇 (상자 위)", "T2", "bowl", "first", RUNS / "eval_baseline_r1", DATA / "T2"),
    ("T8 그릇", "T8", "middle_bowl", "first", RUNS / "eval_baseline_r1", DATA / "T8"),
    ("T9 그릇", "T9", "bowl", "first", RUNS / "eval_baseline_r1", DATA / "T9"),
    ("T7 그릇 (baseline 모델)", "T7", "bowl", "nearest", RUNS / "eval_baseline_r1", DATA / "T7"),
    ("T7 그릇 (H3 모델)", "T7", "bowl", "nearest", RUNS / "eval_t7grasp55_r1", EXP / "T7_grasp55"),
]
ARM14 = [f"right_arm_{i}" for i in range(7)] + [f"left_arm_{i}" for i in range(7)]
MODEL = build_rby()
FINGER_OPEN_M = 0.045


def fk(names, values, side):
    q = MODEL.q_from_dict({n: float(v) for n, v in zip(names, values)})
    MODEL.fk(q)
    return MODEL.pose(side).translation.copy()


def sustained_closes(cmd_open, min_hold=5):
    out = []
    for h, col in (("right", 0), ("left", 1)):
        f = cmd_open[:, col]
        for i in range(1, len(f)):
            if not f[i] and f[i - 1]:
                j = i
                while j < len(f) and not f[j]:
                    j += 1
                if j - i >= min_hold:
                    out.append((i, h, j))
    return sorted(out)


def pick(closes, tcp, obj, which):
    if not closes:
        return None
    if which == "first":
        return closes[0]
    return min(closes, key=lambda c: np.linalg.norm(tcp[c[1]][c[0], :2] - obj[c[0], :2]))


def load_eval(root, task, obj, which):
    eps = []
    for f in sorted((root / task).glob("episode_seed*.npz")):
        z = np.load(f)
        tr = [json.loads(x) for x in z["trace"]]
        if not tr or obj not in tr[0]:
            continue
        a = z["actions"]
        marks = json.loads(str(z["landmarks"])) if "landmarks" in z else {}
        tcp = {"left": np.array([r["tcp_left"] for r in tr]), "right": np.array([r["tcp_right"] for r in tr])}
        op = {"left": np.array([r["open_left"] for r in tr]), "right": np.array([r["open_right"] for r in tr])}
        o = np.array([r[obj] for r in tr])
        c = pick(sustained_closes(np.c_[a[:, 14] > 0.5, a[:, 15] > 0.5]), tcp, o, which)
        success = bool(z["success"])
        stage = "" if success else fa.classify(task, tr, marks)[0]
        e = dict(src="ok" if success else "fail", stage=stage, seed=int(f.stem.replace("episode_seed", "")), n=len(tr), tcp=tcp, opening=op, obj=o, close=c,
                 cmd=(lambda i, h, a=a: fk(ARM14, a[i, :14], h)))   # a=a: bind this episode (fixed 2026-12-12; before, every episode used the LAST episode's actions)
        eps.append(e)
    return eps


def load_demos(folder, task, obj, which):
    root = folder / "oracle_raw"
    if not root.is_dir():
        root = folder / "oracle_raw_meta"
    env = json.loads((REPO / f"environments/T{int(task[1:]):02d}.json").read_text())
    base, yaw = env["robot_base_world"], env["robot_yaw_rad"]
    cs, sn = np.cos(yaw), np.sin(yaw)
    ent = next(o for o in env["objects"] if o["name"] == obj)
    keys = (ent.get("source_name", ent["name"]), ent["prim"].split("/")[-1])
    eps = []
    for ep in sorted(p.parent for p in root.glob("episode-*/success_state.jsonl")):
        meta = json.loads((ep / "episode.json").read_text()); names = meta["joint_names"]
        z = np.load(ep / "trajectory.npz")
        ee, cmd, act, state = z["observation.ee_pose"], z["teleop.command"], z["action"], z["observation.state"]
        n = len(ee)
        co = np.ones((n, 2), bool); cur = {"right": True, "left": True}
        for i in range(n):
            cur["right" if cmd[i, 6] > 0.5 else "left"] = bool(cmd[i, 7] > 0.5)
            co[i] = [cur["right"], cur["left"]]
        com = []
        for line in (ep / "success_state.jsonl").open():
            d = json.loads(line)
            src = d["rigid_objects"].get(keys[0]) or d["rigid_objects"].get(keys[1]) or d["articulations"].get(keys[0]) or d["articulations"].get(keys[1])
            p = src["data"]["body_com_pos_w"][0][0]
            x, y = np.array([[cs, sn], [-sn, cs]]) @ (np.asarray(p[:2]) - np.asarray(base[:2]))
            com.append([x, y, p[2] - base[2]])
        com = np.array(com[:n])
        lay = json.loads((ep / "initial_state.json").read_text()).get("layout", {}).get("objects_robot_frame", {})
        o = com.copy()
        if obj in lay:      # same definition as the evaluation (AABB centre); the object does not move before the grasp
            o[:, 0] += lay[obj]["x"] - com[0, 0]; o[:, 1] += lay[obj]["y"] - com[0, 1]
        tcp = {"left": ee[:, 0:3].astype(float), "right": ee[:, 7:10].astype(float)}
        f = {s: (names.index(f"gripper_finger_{s[0]}1"), names.index(f"gripper_finger_{s[0]}2")) for s in ("left", "right")}
        op = {s: np.clip(((state[:, f[s][1]] - state[:, f[s][0]]) / 2) / FINGER_OPEN_M, 0, 1) for s in f}
        c = pick(sustained_closes(co), tcp, o, which)
        eps.append(dict(src="demo", stage="", seed=-1, n=n, tcp=tcp, opening=op, obj=o, close=c, com_minus_centre=(com[0, :2] - o[0, :2]),
                        cmd=(lambda i, h, act=act, names=names: fk(names, act[i], h))))
    return eps


def rel(e, i):
    """Hand position relative to the object: (dx, dy) from the object centre, absolute z of the hand."""
    _, h, _ = e["close"]
    t = e["tcp"][h][i]
    return np.array([t[0] - e["obj"][i, 0], t[1] - e["obj"][i, 1], t[2]])


def analyse(label, task, obj, which, eval_root, demo_dir):
    demos = [e for e in load_demos(demo_dir, task, obj, which) if e["close"]]
    ev = [e for e in load_eval(eval_root, task, obj, which) if e["close"]]
    K = 70
    # reference approach path (object frame xy, absolute z), k steps before the close, averaged over demonstrations
    paths = np.array([[rel(e, max(e["close"][0] - k, 0)) for k in range(K)] for e in demos])
    ref = paths.mean(0)                                   # [K, 3]
    ref_sd = paths[:, 0, :].std(0)                        # spread of the demonstrated grasp point
    out = {"label": label, "n_demo": len(demos)}
    rows = []
    for e in demos + ev:
        i, h, j = e["close"]
        r = rel(e, i)
        d = np.linalg.norm(ref - r, axis=1)
        k = int(d.argmin())
        err = r - ref[0]
        dist = lambda s: float(np.linalg.norm(rel(e, s) - ref[0]))
        speed = (dist(max(i - 5, 0)) - dist(i)) / 5.0     # m/step toward the demonstrated grasp point
        c = e["cmd"](i, h)
        cmd_rel = np.array([c[0] - e["obj"][i, 0], c[1] - e["obj"][i, 1], c[2]])
        lift = float(np.nanmax(e["obj"][i:j, 2]) - e["obj"][i, 2]) if j > i else 0.0
        # demonstration timing: arrival (within 5 mm of where it closes and slower than 1 mm/step) -> close -> lift
        arrive = i
        while arrive > 0 and np.linalg.norm(e["tcp"][h][arrive - 1] - e["tcp"][h][i]) < 0.005:
            arrive -= 1
        up = [s for s in range(i, min(j, e["n"])) if e["tcp"][h][s, 2] - e["tcp"][h][i, 2] > 0.005]
        rows.append(dict(src=e["src"], stage=e["stage"], seed=e["seed"], close=i, hand=h, tau=k, residual=float(d[k]), err=err.tolist(), err_norm=float(np.linalg.norm(err)),
                         err_xy=float(np.linalg.norm(err[:2])), speed=speed, cmd_err=(cmd_rel - ref[0]).tolist(), cmd_err_norm=float(np.linalg.norm(cmd_rel - ref[0])),
                         cmd_minus_act=float(np.linalg.norm(cmd_rel - r)), lift=lift, obj_xy=e["obj"][i, :2].tolist(), obj0_xy=e["obj"][0, :2].tolist(),
                         hand_xy=e["tcp"][h][i, :2].tolist(), dwell=i - arrive, close_to_lift=(up[0] - i) if up else None,
                         opening_hold=float(np.median(e["opening"][h][min(i + 15, j - 1):j])) if j - i > 16 else float(e["opening"][h][min(i + 5, e["n"] - 1)]),
                         obj_moved_before=float(np.linalg.norm(e["obj"][i, :2] - e["obj"][0, :2]))))
    for r in rows:
        if r["src"] == "demo":
            r["grp"] = "demo"
        elif r["lift"] >= 0.03:
            r["grp"] = "lifted"          # the object was lifted by this grasp (whatever happened later)
        else:
            r["grp"] = "missed"          # this grasp did not lift the object
        if r["err_norm"] < 0.010:
            r["cls"] = "on target"
        elif r["tau"] >= 3 and r["residual"] < 0.010:
            r["cls"] = "late (on the path, behind)"
        elif r["tau"] < 3:
            r["cls"] = "off the path"
        else:
            r["cls"] = "late and off the path"
    out["rows"] = rows
    out["ref0"] = ref[0].tolist(); out["ref_sd"] = ref_sd.tolist()
    out["descent"] = [float(ref[k, 2] - ref[0, 2]) for k in (5, 10, 15, 20, 30)]
    out["com_minus_centre"] = np.mean([e["com_minus_centre"] for e in demos], axis=0).tolist()
    return out


def med(rows, f, fmt="{:.1f}", scale=1.0):
    xs = [f(r) * scale for r in rows if f(r) is not None]
    return (fmt.format(st.median(xs)) + f" [{fmt.format(min(xs))}..{fmt.format(max(xs))}]") if xs else "기록 없음"


def slope(rows, ax):
    if len(rows) < 5:
        return "표본 부족"
    x = np.array([r["obj_xy"][ax] for r in rows]); y = np.array([r["hand_xy"][ax] for r in rows])
    if x.std() < 1e-4:
        return "물체 위치 고정"
    a, b = np.polyfit(x, y, 1)
    return f"{a:.2f} (물체 위치 범위 {100 * (x.max() - x.min()):.0f}cm, r={np.corrcoef(x, y)[0, 1]:.2f})"


def main():
    L = ["# 파지 실패 진단: 닫는 순간 손이 왜 2~5cm 벗어나 있는가", "",
         "읽기 전용 분석(`diagnose_grasp.py`). 좌표는 로봇 기준 x 앞(이 파지들의 접근 깊이 방향), y 왼쪽, z 위. 오차는 '시범이 닫는 순간의 손 위치(물체 기준)'와의 차이.",
         "묶음: 시범 / 들어 올림(이 파지로 물체가 3cm 이상 들림) / 놓침(들리지 않음). τ 는 닫는 순간의 손이 시범 접근 경로의 몇 step 전 위치와 가장 가까운지, 벗어난 양은 그 가장 가까운 점까지의 거리.",
         "분류: 정확(오차 1cm 미만) / 늦음(τ≥3 이고 경로에서 1cm 미만) / 어긋남(τ<3 이고 오차 1cm 이상) / 늦고 어긋남.", ""]
    allout = []
    summary = []
    for tgt in TARGETS:
        o = analyse(*tgt); allout.append(o)
        rows = o["rows"]; g = {k: [r for r in rows if r["grp"] == k] for k in ("demo", "lifted", "missed")}
        L += [f"## {o['label']}  (시범 {len(g['demo'])}, 들어 올림 {len(g['lifted'])}, 놓침 {len(g['missed'])})", "",
              f"시범이 닫는 순간의 손 위치(물체 중심 기준): dx {100*o['ref0'][0]:+.1f}cm, dy {100*o['ref0'][1]:+.1f}cm, 손 높이 z {o['ref0'][2]:.3f}m "
              f"(시범 간 표준편차 {100*o['ref_sd'][0]:.2f} / {100*o['ref_sd'][1]:.2f} / {100*o['ref_sd'][2]:.2f}cm). "
              f"시범 접근 경로의 높이: 닫기 5/10/15/20/30 step 전에 +{100*o['descent'][0]:.1f} / +{100*o['descent'][1]:.1f} / +{100*o['descent'][2]:.1f} / +{100*o['descent'][3]:.1f} / +{100*o['descent'][4]:.1f}cm.", "",
              "| 측정 (중앙값 [최소..최대]) | 시범 | 들어 올림 | 놓침 |", "|---|---|---|---|"]
        def row(name, f, fmt="{:.1f}", scale=1.0):
            L.append(f"| {name} | {med(g['demo'], f, fmt, scale)} | {med(g['lifted'], f, fmt, scale)} | {med(g['missed'], f, fmt, scale)} |")
        row("닫는 step", lambda r: r["close"], "{:.0f}")
        row("오차 크기 (cm)", lambda r: r["err_norm"], "{:.1f}", 100)
        row("오차 x: 접근 깊이 (cm, +면 더 감)", lambda r: r["err"][0], "{:+.1f}", 100)
        row("오차 y: 좌우 (cm)", lambda r: r["err"][1], "{:+.1f}", 100)
        row("오차 z: 높이 (cm, +면 덜 내려감)", lambda r: r["err"][2], "{:+.1f}", 100)
        row("시간 지연 τ (step)", lambda r: r["tau"], "{:.0f}")
        row("경로에서 벗어난 양 (cm)", lambda r: r["residual"], "{:.1f}", 100)
        row("닫기 직전 5 step 접근 속도 (cm/step)", lambda r: r["speed"], "{:+.2f}", 100)
        row("명령 위치의 오차 크기 (cm)", lambda r: r["cmd_err_norm"], "{:.1f}", 100)
        row("명령 위치와 실제 손의 거리 (cm)", lambda r: r["cmd_minus_act"], "{:.1f}", 100)
        row("닫기 전 물체가 밀린 거리 (cm)", lambda r: r["obj_moved_before"], "{:.1f}", 100)
        row("잡는 자세에 머문 step (도착~닫기)", lambda r: r["dwell"], "{:.0f}")
        row("닫기~들어 올리기 시작 (step)", lambda r: r["close_to_lift"], "{:.0f}")
        row("쥐고 있을 때 그리퍼 열림 정도 (1=열림)", lambda r: r["opening_hold"], "{:.2f}")
        cls = lambda rs: ", ".join(f"{k} {v}" for k, v in collections.Counter(r["cls"] for r in rs).most_common()) or "-"
        pol = g["lifted"] + g["missed"]
        L += ["", f"분류 — 들어 올림: {cls(g['lifted'])}  /  놓침: {cls(g['missed'])}",
              f"물체 위치를 따라가는 정도(닫는 순간 손 위치 대 물체 위치의 기울기, 1.0 이면 완전히 따라감) — x: 시범 {slope(g['demo'], 0)}, 정책 {slope(pol, 0)}  /  y: 시범 {slope(g['demo'], 1)}, 정책 {slope(pol, 1)}",
              f"그리퍼 여유 단서: 시범에서 물체를 쥔 상태의 열림 정도 {med(g['demo'], lambda r: r['opening_hold'], '{:.2f}')} → 손가락 한쪽 여유 약 {100 * FINGER_OPEN_M * (1 - st.median([r['opening_hold'] for r in g['demo']])):.1f}cm (완전히 벌린 폭과 쥔 폭의 차이의 절반; 물체 폭 자체는 기록 없음).", ""]
        ms = g["missed"]
        if ms:
            c = collections.Counter(r["cls"] for r in ms)
            summary.append((o["label"], len(g["lifted"]), len(ms), st.median([r["err"][0] for r in ms]) * 100, st.median([r["err"][1] for r in ms]) * 100, st.median([r["err"][2] for r in ms]) * 100,
                            st.median([r["tau"] for r in ms]), st.median([r["residual"] for r in ms]) * 100, st.median([r["speed"] for r in ms]) * 100,
                            st.median([r["cmd_err_norm"] for r in ms]) * 100, st.median([r["cmd_minus_act"] for r in ms]) * 100, dict(c)))
    L += ["## 요약 (놓친 파지)", "", "| 대상 | 들어 올림 / 놓침 | 오차 x / y / z 중앙값 (cm) | τ (step) | 경로에서 벗어난 양 (cm) | 접근 속도 (cm/step) | 명령 오차 / 명령-실제 (cm) | 분류 |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {s[0]} | {s[1]} / {s[2]} | {s[3]:+.1f} / {s[4]:+.1f} / {s[5]:+.1f} | {s[6]:.0f} | {s[7]:.1f} | {s[8]:+.2f} | {s[9]:.1f} / {s[10]:.1f} | {', '.join(f'{k} {v}' for k, v in s[11].items())} |")
    out = RUNS / "logs/grasp_diagnosis.md"
    out.write_text("\n".join(L) + "\n")
    json.dump(allout, open(out.with_suffix(".json"), "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
