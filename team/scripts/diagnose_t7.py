"""T7 (open the top drawer, put the bowl inside): why does the policy fail? Read-only analysis.

  nice -n 19 python diagnose_t7.py [--eval ~/vla_lab_runs/eval_baseline_r1] [--out <eval>/diagnosis/t7_deep.md]

Compares demonstrations / successful / failed evaluation episodes with the same measurements.
Signals: TCP positions, measured gripper opening (1 = open, ~0 = closed on nothing), gripper command,
drawer joint, bowl centre, handle position at reset (robot frame: x forward, y left, z up; the drawer opens toward -x).
"""
import argparse, collections, json, os, statistics as st, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path.insert(0, str(REPO / "vla_lab/scripts"))
import failure_analysis as fa  # noqa: E402

J = "StorageFurniture136_Drawer001_joint"
NEED = 0.3 * 0.2296
FINGER_OPEN_M = 0.045
DATA = Path(os.environ.get("T7_DEMO_DIR", str(Path.home() / "datasets/vla_lab/T7"))).expanduser()   # demonstrations to compare with


def load_eval(root):
    eps = []
    for f in sorted((root / "T7").glob("episode_seed*.npz")):
        z = np.load(f)
        tr = [json.loads(x) for x in z["trace"]]
        a = z["actions"]
        marks = json.loads(str(z["landmarks"]))
        e = dict(src="ok" if bool(z["success"]) else "fail", seed=int(f.stem.replace("episode_seed", "")), n=len(tr),
                 tcp={"left": np.array([r["tcp_left"] for r in tr]), "right": np.array([r["tcp_right"] for r in tr])},
                 opening={"left": np.array([r["open_left"] for r in tr]), "right": np.array([r["open_right"] for r in tr])},
                 cmd_open={"left": a[:, 15] > 0.5, "right": a[:, 14] > 0.5},
                 q=np.array([r.get(J, 0.0) for r in tr]), bowl=np.array([r["bowl"] for r in tr]), handle0=np.array(marks["handle"]),
                 others={k: np.array(tr[0][k]) for k in ("plate", "wine_bottle", "cream_cheese") if k in tr[0]})
        if e["src"] == "fail":
            e["stage"], e["why"] = fa.classify("T7", tr, marks)
        eps.append(e)
    return eps


def load_demos(handle0):
    root = DATA / "oracle_raw"
    if not root.is_dir():
        root = DATA / "oracle_raw_meta"
    env = json.loads((REPO / "environments/T07.json").read_text())
    base, yaw = env["robot_base_world"], env["robot_yaw_rad"]
    c, s = np.cos(yaw), np.sin(yaw)

    def rob(p):
        x, y = np.array([[c, s], [-s, c]]) @ (np.asarray(p[:2]) - np.asarray(base[:2]))
        return [x, y, p[2] - base[2]]

    seeds = {json.loads(l)["raw"]: json.loads(l)["seed"] for l in (root / "oracle_attempts.jsonl").read_text().splitlines() if json.loads(l).get("raw")}
    eps = []
    for ep in sorted(p.parent for p in root.glob("episode-*/success_state.jsonl")):
        meta = json.loads((ep / "episode.json").read_text())
        names = meta["joint_names"]
        z = np.load(ep / "trajectory.npz")
        st_, ee, cmd = z["observation.state"], z["observation.ee_pose"], z["teleop.command"]
        n = len(ee)
        f = {s_: (names.index(f"gripper_finger_{s_[0]}1"), names.index(f"gripper_finger_{s_[0]}2")) for s_ in ("left", "right")}
        opening = {s_: np.clip(((st_[:, f[s_][1]] - st_[:, f[s_][0]]) / 2) / FINGER_OPEN_M, 0, 1) for s_ in f}
        co = {"left": np.ones(n, bool), "right": np.ones(n, bool)}
        cur = {"left": True, "right": True}
        for i in range(n):
            cur["right" if cmd[i, 6] > 0.5 else "left"] = bool(cmd[i, 7] > 0.5)
            co["left"][i], co["right"][i] = cur["left"], cur["right"]
        q, bowl = [], []
        for line in (ep / "success_state.jsonl").open():
            d = json.loads(line)
            for art in d["articulations"].values():
                jn = art["data"].get("joint_names", [])
                if J in jn:
                    q.append(art["data"]["joint_pos"][0][jn.index(J)])
            bowl.append(rob(d["rigid_objects"]["akita_black_bowl"]["data"]["body_com_pos_w"][0][0]))
        eps.append(dict(src="demo", seed=seeds.get(ep.name, -1), n=n, tcp={"left": ee[:, 0:3].astype(float), "right": ee[:, 7:10].astype(float)},
                        opening=opening, cmd_open=co, q=np.array(q[:n]), bowl=np.array(bowl[:n]), handle0=handle0, others={}))
    return eps


def sw(flags, kind):
    return [i for i in range(1, len(flags)) if flags[i] != flags[i - 1] and (flags[i] if kind == "open" else not flags[i])]


def measure(e):
    r = {"src": e["src"], "seed": e["seed"], "stage": e.get("stage", ""), "steps": e["n"]}
    q, n, h0 = e["q"], e["n"], e["handle0"]
    closes = sorted((i, s_) for s_ in ("left", "right") for i in sw(e["cmd_open"][s_], "close"))
    # the hand that works on the handle: nearest to the handle at its first close
    # the first close that is held for at least 10 steps (1-3 step flickers of the command are counted separately)
    best, flickers = None, 0
    for i, s_ in closes:
        nxt = [j for j in sw(e["cmd_open"][s_], "open") if j > i]
        if (nxt[0] - i if nxt else n - i) >= 10:
            best = (0.0, i, s_)
            break
        flickers += 1
    if best is None and closes:
        best = (0.0, closes[0][0], closes[0][1])
    r["flickers_before_grasp"] = flickers
    r["q_max"], r["q_final"] = float(q.max()), float(q[-1])
    r["i_max"] = int(q.argmax())
    r["crossed"] = bool((q >= NEED).any())
    r["pushback"] = float(q.max() - q[-1])
    r["bowl_x0"], r["bowl_y0"] = float(e["bowl"][0, 0]), float(e["bowl"][0, 1])
    if best is None:
        r["pull_class"] = "no close command"
        return r
    _, ic, hnd = best
    tcp, op, co = e["tcp"][hnd], e["opening"][hnd], e["cmd_open"][hnd]
    r["hand"], r["close_step"] = hnd, ic
    err = tcp[ic] - h0
    r["err_x"], r["err_y"], r["err_z"] = (float(v) for v in err)   # x: pull direction (negative = hand in front of the handle, toward the robot)
    rel = [j for j in sw(co, "open") if j > ic]
    irel = rel[0] if rel else n - 1
    r["release_step"] = irel if rel else None
    mv = np.flatnonzero(q > 0.003)
    m0 = int(mv[0]) if len(mv) else None
    r["move_start"] = m0
    # gripper closure once the fingers have settled (15 steps after the close command) and before the release
    settle = min(ic + 15, irel - 1) if irel - 1 > ic else ic
    r["opening_settled"] = float(op[settle])
    r["opening_min_hold"] = float(op[ic:irel].min()) if irel > ic else float(op[ic])
    r["q_at_release"] = float(q[min(irel, n - 1)])
    r["hand_travel_x"] = float(tcp[ic, 0] - tcp[min(irel, n - 1), 0])     # how far the hand moved toward the robot while "closed"
    # slip: the hand moves away from the handle while the command is still "closed"
    ref = ic if m0 is None else min(m0, irel)
    off = (tcp[:, 0] - tcp[ref, 0]) + (q - q[ref])       # 0 if the drawer follows the hand exactly; negative if the hand outruns it
    slip = [t for t in range(ref, irel) if off[t] < -0.010]
    r["slip_step"] = slip[0] if slip else None
    if slip:
        t = slip[0]
        r["q_at_slip"], r["opening_at_slip"] = float(q[t]), float(op[t])
        r["opening_after_slip"] = float(op[min(t + 8, irel - 1)]) if irel - 1 > t else float(op[t])
        r["slip_minus_close"] = t - ic
    # classification of the pull
    if r["q_at_release"] >= 0.15:
        r["pull_class"] = "full pull"
    elif m0 is None or float(q[: irel + 1].max()) < 0.01:
        r["pull_class"] = "never moved the drawer" + (" (fingers closed on nothing)" if r["opening_settled"] < 0.15 else " (fingers stopped on something)")
    elif slip:
        r["pull_class"] = "slipped while commanded closed"
    else:
        r["pull_class"] = "released early (short pull, no slip)"
    # push-back after the maximum
    if r["pushback"] > 0.010:
        im = r["i_max"]
        after = np.flatnonzero((q < q.max() - 0.005) & (np.arange(n) > im))
        t = int(after[0]) if len(after) else None
        r["push_step"] = t
        if t is not None:
            handle_now = h0 + np.array([-q[t], 0.0, 0.0])
            r["push_d_left"] = float(np.linalg.norm(e["tcp"]["left"][t] - handle_now))
            r["push_d_right"] = float(np.linalg.norm(e["tcp"]["right"][t] - handle_now))
            r["push_dx_left"] = float(e["tcp"]["left"][t][0] - handle_now[0])     # > 0: hand is beyond the front panel (over / inside the drawer side)
            r["push_dz_left"] = float(e["tcp"]["left"][t][2] - handle_now[2])
            r["push_d_bowl"] = float(np.linalg.norm(e["bowl"][t] - handle_now))
            lifted = e["bowl"][t, 2] - e["bowl"][0, 2] > 0.03
            moved = np.linalg.norm(e["bowl"][t, :2] - e["bowl"][0, :2]) > 0.03
            near = min(r["push_d_left"], r["push_d_right"])
            if rel and t - irel <= 45:
                phase = "pulling hand leaving the handle (<= 3 s after release)"
            elif lifted:
                phase = "carrying / lowering the bowl"
            elif moved:
                phase = "after the bowl was moved (placing or pushed)"
            else:
                phase = "moving to the bowl (bowl untouched)"
            r["push_phase"] = phase
            r["push_rate"] = float((q[t] - q[min(t + 15, n - 1)]))            # how much it moves in the next second
            r["push_steps_after_release"] = (t - irel) if rel else None
            r["push_nearest_hand"] = "left" if r["push_d_left"] <= r["push_d_right"] else "right"
            r["push_near_dist"] = near
    return r


def med(rows, k, f="{:.3f}"):
    xs = [float(r[k]) for r in rows if r.get(k) is not None and not isinstance(r.get(k), (str, bool))]
    if not xs:
        return "기록 없음"
    return f.format(st.median(xs)) + " [" + f.format(min(xs)) + ".." + f.format(max(xs)) + f"] n={len(xs)}"


def table(title, rows3, keys):
    out = [f"### {title}", "", "| 측정 (중앙값 [최소..최대]) | 시범 | 정책 성공 | 정책 실패 |", "|---|---|---|---|"]
    for label, k, f in keys:
        out.append(f"| {label} | {med(rows3['demo'], k, f)} | {med(rows3['ok'], k, f)} | {med(rows3['fail'], k, f)} |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", type=Path, default=Path.home() / "vla_lab_runs/eval_baseline_r1")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    root = a.eval.expanduser().resolve()
    out = a.out or root / "diagnosis" / "t7_deep.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    ev = load_eval(root)
    h0s = np.array([e["handle0"] for e in ev])
    demos = load_demos(h0s[0])
    R = [measure(e) for e in demos + ev]
    g = {s_: [r for r in R if r["src"] == s_] for s_ in ("demo", "ok", "fail")}
    L = [f"# T7 심층 진단 ({root.name}: 성공 {len(g['ok'])}, 실패 {len(g['fail'])}; 시범 {len(g['demo'])})", "",
         f"손잡이 초기 위치(평가 50회): x {h0s[:,0].min():.4f}..{h0s[:,0].max():.4f}, y {h0s[:,1].min():.4f}..{h0s[:,1].max():.4f}, z {h0s[:,2].min():.4f}..{h0s[:,2].max():.4f} "
         "(고정이면 최소=최대). 시범의 손잡이 위치는 기록에 없어 같은 값을 썼다. 좌표: x 앞, y 왼쪽, z 위, 서랍은 -x 로 열린다.", ""]
    L.append(table("1. 손잡이를 잡는 순간", g, [
        ("그리퍼 닫는 step (10 step 이상 유지된 첫 닫기)", "close_step", "{:.0f}"), ("그 전에 1~3 step 짜리 닫기 깜빡임 횟수", "flickers_before_grasp", "{:.0f}"),
        ("손-손잡이 오차 x (당기는 방향, m)", "err_x", "{:+.4f}"), ("오차 y (좌우, m)", "err_y", "{:+.4f}"), ("오차 z (높이, m)", "err_z", "{:+.4f}"),
        ("닫힌 뒤 그리퍼 열림 정도 (1=열림, 0=완전히 닫힘)", "opening_settled", "{:.3f}"), ("잡고 있는 동안 최소 열림", "opening_min_hold", "{:.3f}"),
        ("서랍이 움직이기 시작한 step", "move_start", "{:.0f}"), ("그리퍼 여는 step", "release_step", "{:.0f}"),
        ("닫은 채 손이 당긴 거리 (m)", "hand_travel_x", "{:.3f}"), ("손 뗄 때 서랍 열림 (m)", "q_at_release", "{:.3f}"),
        ("서랍 최대 열림 (m)", "q_max", "{:.3f}"), ("서랍 최종 열림 (m, 기준 0.0689)", "q_final", "{:.3f}")]))
    L += ["### 2. 당김 분류 (episode 수)", "", "| 분류 | 시범 | 정책 성공 | 정책 실패 |", "|---|---|---|---|"]
    classes = sorted({r["pull_class"] for r in R})
    for c in classes:
        L.append(f"| {c} | " + " | ".join(str(sum(1 for r in g[s_] if r['pull_class'] == c)) for s_ in ("demo", "ok", "fail")) + " |")
    sl = {s_: [r for r in g[s_] if r.get("slip_step") is not None] for s_ in g}
    L += ["", table("2b. 미끄러진 episode 의 미끄러지는 순간 (손이 서랍보다 1cm 앞서간 첫 step, 그리퍼 명령은 닫힘)", sl, [
        ("미끄러진 step", "slip_step", "{:.0f}"), ("닫은 뒤 몇 step 만에", "slip_minus_close", "{:.0f}"),
        ("그때 서랍 열림 (m)", "q_at_slip", "{:.3f}"), ("그때 그리퍼 열림 정도", "opening_at_slip", "{:.3f}"),
        ("0.5초 뒤 그리퍼 열림 정도", "opening_after_slip", "{:.3f}"), ("잡는 순간 오차 x (m)", "err_x", "{:+.4f}"),
        ("잡는 순간 오차 z (m)", "err_z", "{:+.4f}"), ("닫힌 뒤 열림 정도", "opening_settled", "{:.3f}")])]
    # full-pull vs not, by grasp error
    fp = {"demo": g["demo"], "ok": [r for r in g["ok"] + g["fail"] if r["pull_class"] == "full pull"], "fail": [r for r in g["ok"] + g["fail"] if r["pull_class"] != "full pull"]}
    L += ["### 2c. 정책 50회를 당김 결과로 다시 나눔 (열: 시범 / 끝까지 당김 / 끝까지 못 당김)", "",
          "| 측정 | 시범 | 정책: 끝까지 당김 | 정책: 못 당김 |", "|---|---|---|---|"]
    for label, k, f in [("episode 수", None, None), ("오차 x (m)", "err_x", "{:+.4f}"), ("오차 y (m)", "err_y", "{:+.4f}"), ("오차 z (m)", "err_z", "{:+.4f}"),
                        ("닫힌 뒤 열림 정도", "opening_settled", "{:.3f}"), ("닫는 step", "close_step", "{:.0f}")]:
        if k is None:
            L.append(f"| {label} | {len(fp['demo'])} | {len(fp['ok'])} | {len(fp['fail'])} |")
        else:
            L.append(f"| {label} | {med(fp['demo'], k, f)} | {med(fp['ok'], k, f)} | {med(fp['fail'], k, f)} |")
    pb = {s_: [r for r in g[s_] if r.get("push_step") is not None] for s_ in g}
    crossed_back = [r for r in g["fail"] if r["crossed"] and r["q_final"] < NEED]
    L += ["", f"### 3. 열었다가 다시 밀려 들어간 경우 (최대에서 1cm 넘게 줄어든 episode: 시범 {len(pb['demo'])}, 성공 {len(pb['ok'])}, 실패 {len(pb['fail'])}; "
          f"그중 기준을 넘었다가 기준 아래로 끝난 실패 {len(crossed_back)}회)", ""]
    L.append(table("밀려 들어가기 시작한 순간 (최대에서 5mm 줄어든 첫 step)", pb, [
        ("시작 step", "push_step", "{:.0f}"), ("그리퍼를 연 뒤 몇 step", "push_steps_after_release", "{:.0f}"),
        ("왼손-손잡이 거리 (m)", "push_d_left", "{:.3f}"), ("오른손-손잡이 거리 (m)", "push_d_right", "{:.3f}"),
        ("왼손 x - 손잡이 x (m, +면 서랍 안쪽)", "push_dx_left", "{:+.3f}"), ("왼손 z - 손잡이 z (m)", "push_dz_left", "{:+.3f}"),
        ("그릇-손잡이 거리 (m)", "push_d_bowl", "{:.3f}"), ("다음 1초 동안 닫힌 양 (m)", "push_rate", "{:.3f}"),
        ("전체 되돌아간 양 (m)", "pushback", "{:.3f}")]))
    L += ["| 밀려 들어갈 때의 단계 | 시범 | 정책 성공 | 정책 실패 | (실패 중 기준 넘었다가 아래로 끝난 것) |", "|---|---|---|---|---|"]
    for ph in sorted({r["push_phase"] for s_ in pb for r in pb[s_]}):
        L.append(f"| {ph} | " + " | ".join(str(sum(1 for r in pb[s_] if r['push_phase'] == ph)) for s_ in ("demo", "ok", "fail"))
                 + f" | {sum(1 for r in crossed_back if r.get('push_phase') == ph)} |")
    L += ["", f"시범 전체({len(g['demo'])}개)의 되돌아간 양: {med(g['demo'], 'pushback')} m. 정책 성공: {med(g['ok'], 'pushback')} m. 정책 실패: {med(g['fail'], 'pushback')} m.", ""]
    # 4. stage vs class
    L += ["### 4. 실패 단계(failure_analysis)와 위 분류의 대응 (실패 39회)", "", "| 실패 단계 | 당김 분류 | 기준 넘었다가 아래로 끝남 | 횟수 |", "|---|---|---|---|"]
    cnt = collections.Counter((r["stage"], r["pull_class"], "예" if (r["crossed"] and r["q_final"] < NEED) else ("기준 못 넘음" if not r["crossed"] else "아니오(서랍은 열림)")) for r in g["fail"])
    for (stg, pc, cb), v in sorted(cnt.items(), key=lambda kv: (kv[0][0], -kv[1])):
        L.append(f"| {fa.STAGE_KO.get(stg, stg)} | {pc} | {cb} | {v} |")
    # 5. layout
    pol = g["ok"] + g["fail"]
    y = np.array([1.0 if r["src"] == "ok" else 0.0 for r in pol])
    full = np.array([1.0 if r["pull_class"] == "full pull" else 0.0 for r in pol])
    L += ["", "### 5. 초기 배치와의 관계 (정책 50회)", ""]
    for label, v in (("그릇 초기 x", [r["bowl_x0"] for r in pol]), ("그릇 초기 y", [r["bowl_y0"] for r in pol]), ("seed 순서", [r["seed"] for r in pol])):
        v = np.array(v, float)
        L.append(f"- {label}: 성공과의 상관 r = {np.corrcoef(v, y)[0,1]:+.2f}, '끝까지 당김'과의 상관 r = {np.corrcoef(v, full)[0,1]:+.2f} "
                 f"(성공 중앙값 {np.median(v[y==1]):.3f}, 실패 중앙값 {np.median(v[y==0]):.3f})")
    L.append(f"- 서랍·손잡이 초기 위치는 50회 모두 같다(위 범위 참조). 다른 물체(접시·와인병·크림치즈)의 위치는 첫 step 값만 기록되어 있다.")
    for k in ("plate", "wine_bottle", "cream_cheese"):
        d = np.array([np.linalg.norm(e["others"][k][:2] - e["handle0"][:2]) for e in ev if k in e["others"]])
        yy = np.array([1.0 if e["src"] == "ok" else 0.0 for e in ev if k in e["others"]])
        ff = np.array([1.0 if r["pull_class"] == "full pull" else 0.0 for r in [measure(e) for e in ev if k in e["others"]]])
        L.append(f"- {k}-손잡이 수평 거리: 성공과의 상관 r = {np.corrcoef(d, yy)[0,1]:+.2f}, '끝까지 당김'과의 상관 r = {np.corrcoef(d, ff)[0,1]:+.2f}")
    L += ["", "### episode 별 값", "", "| 구분 | seed | 단계 | 당김 분류 | 닫는 step | 오차 x | 오차 z | 닫힌 뒤 열림 | 손 뗄 때 | 최대 | 최종 | 밀림 시작 | 밀릴 때 단계 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(pol, key=lambda r: r["seed"]):
        L.append(f"| {r['src']} | {r['seed']} | {r['stage']} | {r['pull_class']} | {r.get('close_step','')} | {r.get('err_x',float('nan')):+.3f} | {r.get('err_z',float('nan')):+.3f} | "
                 f"{r.get('opening_settled',float('nan')):.2f} | {r.get('q_at_release',float('nan')):.3f} | {r['q_max']:.3f} | {r['q_final']:.3f} | {r.get('push_step','') or ''} | {r.get('push_phase','')} |")
    out.write_text("\n".join(L) + "\n")
    json.dump(R, open(out.with_suffix(".json"), "w"), default=lambda o: None)
    print("wrote", out)


if __name__ == "__main__":
    main()
