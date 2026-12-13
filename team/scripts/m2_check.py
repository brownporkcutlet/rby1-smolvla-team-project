"""margin2 oracle gates: compare test demonstrations (new switch) with the baseline demonstrations of the same seeds.
  python m2_check.py h8  <folder with oracle_raw>     T1: where the bowl ends relative to the plate centre
  python m2_check.py h11 <folder with oracle_raw>     T9: drawer position at the end, and how far it moved after its closest point
  python m2_check.py h9  <folder with oracle_raw>     T2: gripper opening at the lift, bowl held through the carry, placement
  python m2_check.py h10 <folder with oracle_raw>     T5: door angle at the end, hand height at the push
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import diagnose_grasp as dg
DATA = Path.home() / "datasets/vla_lab"
mode, folder = sys.argv[1], Path(sys.argv[2]).expanduser()


def raw(folder):
    r = folder / "oracle_raw"; return r if r.is_dir() else folder / "oracle_raw_meta"


def attempts(folder):
    return {json.loads(l)["seed"]: json.loads(l) for l in (raw(folder) / "oracle_attempts.jsonl").read_text().splitlines()}


def joint_series(folder, a, group_has, joint):
    ep = raw(folder) / a["raw"]; out = []
    for line in (ep / "success_state.jsonl").open():
        d = json.loads(line)
        for k, v in d["articulations"].items():
            names = v["data"]["joint_names"]
            if joint in names:
                out.append(v["data"]["joint_pos"][0][names.index(joint)])
    return np.array(out)


def common(a, b):
    why = []
    if not a.get("saved"): why.append(f"not saved ({a.get('failure_stage')})")
    if a.get("self_contacts"): why.append(f"self contact {list(a['self_contacts'])}")
    extra = sorted(set(a.get("scene_contacts", {})) - set((b or {}).get("scene_contacts", {})))
    worst = max((m[1] for m in a.get("moves", [])), default=0.0)
    return why, extra, worst


task = {"h8": "T1", "h11": "T9", "h9": "T2", "h10": "T5"}[mode]
new, base = attempts(folder), attempts(DATA / task); ok_all = True
if mode == "h9":
    order = lambda f: [p.parent.name for p in sorted(raw(f).glob("episode-*/success_state.jsonl"))]
    demo = lambda f: dict(zip(order(f), dg.load_demos(f, "T2", "bowl", "nearest")))
    Dn, Db = demo(folder), demo(DATA / "T2")
    def carry(e):
        o = e["obj"]; up = np.where(o[:, 2] >= o[0, 2] + 0.03)[0]; tl = int(up[0]); hd = e["tcp"]["left"]; op = e["opening"]["left"]
        rel = [t for t in range(tl, e["n"]) if op[t] > op[tl] + 0.15]; tr_ = rel[0] if rel else e["n"] - 1
        off = o[tl:tr_] - hd[tl:tr_]; dev = np.linalg.norm(off - off[:3].mean(axis=0), axis=1)
        return dict(opening=float(np.median(op[tl:tl + 10])), creep=100 * float(dev.max()), creep_end=100 * float(dev[-1]), steps=tr_ - tl)
for s in sorted(new):
    a, b = new[s], base.get(s); why, extra, worst = common(a, b); txt = ""
    if a.get("saved"):
        ob = a["final_state"]["objects"]
        if mode == "h8":
            d = 100 * (np.array(ob["bowl"][:2]) - np.array(ob["plate"][:2])); db = 100 * (np.array(b["final_state"]["objects"]["bowl"][:2]) - np.array(b["final_state"]["objects"]["plate"][:2])) if b and b.get("saved") else np.array([np.nan, np.nan])
            txt = f"bowl minus plate centre at the end: x {d[0]:+.2f} y {d[1]:+.2f} cm, distance {np.linalg.norm(d):.2f} (baseline x {db[0]:+.2f} y {db[1]:+.2f}, {np.linalg.norm(db):.2f}) | bowl z {ob['bowl'][2]:.3f} (baseline {b['final_state']['objects']['bowl'][2]:.3f})"
            if np.linalg.norm(d) > 1.0: why.append(f"bowl {np.linalg.norm(d):.2f} cm from the plate centre (needs <= 1)")
        if mode == "h11":
            q = 1000 * joint_series(folder, a, None, "StorageFurniture136_Drawer003_joint"); qb = 1000 * joint_series(DATA / "T9", b, None, "StorageFurniture136_Drawer003_joint") if b and b.get("saved") else np.array([np.nan])
            i = int(q.argmin()); ib = int(np.nanargmin(qb)) if len(qb) > 1 else 0
            txt = (f"drawer opening: closest {q.min():.2f} mm at frame {i}, end {q[-1]:.2f} mm, moved back after the closest point {q[i:].max() - q.min():.2f} mm "
                   f"(baseline: closest {np.nanmin(qb):.2f}, end {qb[-1]:.2f}, moved back {np.nanmax(qb[ib:]) - np.nanmin(qb):.2f}) | threshold 1.15 mm | bowl end x {ob['bowl'][0]:.3f} y {ob['bowl'][1]:.3f} z {ob['bowl'][2]:.3f} (baseline {b['final_state']['objects']['bowl'][0]:.3f} {b['final_state']['objects']['bowl'][1]:.3f} {b['final_state']['objects']['bowl'][2]:.3f})")
            if q[i:].max() - q.min() > 0.3: why.append(f"drawer moved back {q[i:].max() - q.min():.2f} mm after its closest point")
            if not q[-1] <= qb[-1] + 0.05: why.append("end position not closer than the baseline's")
        if mode == "h9":
            c = carry(Dn[a["raw"]]); cb = carry(Db[b["raw"]]) if b and b.get("saved") else None
            d = 100 * (np.array(ob["bowl"][:2]) - np.array(ob["plate"][:2]))
            txt = (f"gripper opening at the lift {c['opening']:.3f} (baseline {cb['opening']:.3f}) | bowl moved in the hand during the carry: max {c['creep']:.2f} cm, at the release {c['creep_end']:.2f} "
                   f"(baseline {cb['creep']:.2f}, {cb['creep_end']:.2f}) | carry frames {c['steps']} ({cb['steps']}) | bowl minus plate at the end x {d[0]:+.2f} y {d[1]:+.2f} cm")
            if c["creep"] > cb["creep"] + 1.0: why.append(f"bowl moved {c['creep']:.2f} cm in the hand (baseline {cb['creep']:.2f})")
        if mode == "h10":
            q = joint_series(folder, a, None, "microjoint"); qb = joint_series(DATA / "T5", b, None, "microjoint") if b and b.get("saved") else np.array([np.nan])
            pl = q[(q > 0.05) & (q < 0.6)]; plateau = float(np.median(pl)) if len(pl) else float("nan")
            txt = f"door angle: after the pull (plateau) {plateau:.3f} rad = {np.degrees(plateau):.1f} deg, lowest after the pull {q[int(np.argmax(q > 0.1)):].min():.2f}, end {q[-1]:.2f} rad, max {q.max():.2f} (baseline end {qb[-1]:.2f}) | threshold 0.942"
            if q[-1] < 0.942: why.append("door short")
    print(f"seed {s}: {'PASS' if not why else 'FAIL'} | frames {a.get('frames')} (baseline {b.get('frames') if b else '-'}) | largest move error {100 * worst:.2f} cm | moves {[m[0] for m in a.get('moves', [])] == [m[0] for m in (b or {}).get('moves', [])] and 'same sequence' or [m[0] for m in a.get('moves', [])]} | {txt} | scene contacts not in the baseline: "
          f"{[(k.split('|')[0] + '|' + k.split('/')[-1], a['scene_contacts'][k]['frames']) for k in extra] or 'none'}" + ("" if not why else " | " + " ; ".join(why)))
    ok_all &= not why
print("ALL PASS" if ok_all else "NOT ALL PASS")
sys.exit(0 if ok_all else 1)
