"""Build the private summary page (figures + result tables) from submission/results/results.json.

  nice -n 19 python ~/vla_lab_runs/submission/build_page.py     -> ~/vla_lab_runs/submission/page/index.html (+ figures/)
No personal information goes into the page.
"""
import html, json, shutil
from pathlib import Path

SUB = Path.home() / "vla_lab_runs/submission"; PAGE = SUB / "page"; (PAGE / "figures").mkdir(parents=True, exist_ok=True)
R = json.loads((SUB / "results/results.json").read_text()); C = R["conditions"]
TASKS = [f"T{i}" for i in range(1, 11)]; STK = ["approach", "grasp", "transport", "place", "timeout"]
for f in sorted((SUB / "figures").glob("fig*.png")):
    shutil.copy2(f, PAGE / "figures" / f.name)
e = html.escape


def pct(cr):
    if not cr["n"]: return "평가 중"
    return f"{cr['mean_percent']:.1f}%" + (f" ± {cr['sd_percent']:.1f}" if cr["sd_percent"] is not None else "")


def rounds_note(cr):
    return f"{cr['n']}회 평가" + (f" ({', '.join(str(t) for t in cr['totals'])} / 500)" if cr["n"] else "")


def task_table():
    rows = []
    for c, name in (("baseline", "baseline"), ("combo", "최종 모델"), ("t4pull20", "H2 모델"), ("t7grasp55", "H3 모델"), ("t3x100", "H5 모델"), ("n10", "H1 (재계획 10)")):
        i = C[c]
        for tag, r in i["rounds"].items():
            cells = "".join(f"<td>{r['tasks'][T]['successes'] if T in r['tasks'] else ''}</td>" for T in TASKS)
            rows.append(f"<tr><th scope='row'>{name}</th><td class='tag'>{tag.replace('eval_', '')}</td>{cells}<td class='num strong'>{r.get('total', '')}</td><td class='num'>{r.get('macro_percent', '')}</td></tr>")
        if sum(1 for r in i["rounds"].values() if r["tasks"]) > 1:
            cells = "".join((f"<td>{i['per_task'][T]['mean']:.1f}" + (f"<span class='sd'> ±{i['per_task'][T]['sd']:.1f}</span>" if i['per_task'][T]['sd'] is not None else "") + "</td>") if T in i["per_task"] else "<td></td>" for T in TASKS)
            cr = i["complete_rounds"]
            rows.append(f"<tr class='mean'><th scope='row'>{name}</th><td class='tag'>평균 ± 표준편차</td>{cells}<td class='num'></td><td class='num strong'>{pct(cr) if cr['n'] > 1 else ''}</td></tr>")
    return "<table><thead><tr><th>조건</th><th>평가</th>" + "".join(f"<th>{T}</th>" for T in TASKS) + "<th>합계</th><th>%</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def stage_table():
    rows = []
    for c, name in (("baseline", "baseline"), ("combo", "최종 모델")):
        for tag, r in C[c]["rounds"].items():
            if not r.get("complete"): continue
            cells = "".join("<td>" + "/".join(str(r["tasks"][T]["failure_stages"][k]) for k in STK) + "</td>" for T in TASKS)
            tot = [sum(r["tasks"][T]["failure_stages"][k] for T in TASKS) for k in STK]
            rows.append(f"<tr><th scope='row'>{name}</th><td class='tag'>{tag.replace('eval_', '')}</td>{cells}<td class='strong'>{'/'.join(map(str, tot))}</td></tr>")
    return "<table><thead><tr><th>조건</th><th>평가</th>" + "".join(f"<th>{T}</th>" for T in TASKS) + "<th>전체</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def cond_table():
    names = {"baseline": "baseline", "n10": "H1", "t4pull20": "H2", "t7grasp55": "H3", "t3x100": "H5", "combo": "최종 모델 (H2+H3)"}
    change = {"baseline": "조교 오라클 시범 그대로", "n10": "baseline 모델, 추론 재계획 주기 50 → 10", "t4pull20": "T4 시범의 서랍 당김 0.14 → 0.20m", "t7grasp55": "T7 시범의 손잡이 잡는 위치 +5.5cm (당김 0.200m, 기준 자세 복귀)",
              "t3x100": "T3 시범 50 → 100개", "combo": "H2와 H3를 한 모델에"}
    ran = {"baseline": "단독", "n10": "(baseline 모델)", "t4pull20": "평가·수집과 동시", "t7grasp55": "평가와 동시", "t3x100": "평가와 동시", "combo": "평가·수집·탐침과 동시"}
    rows = []
    for c in ("baseline", "combo", "t4pull20", "t7grasp55", "t3x100", "n10"):
        i = C[c]; ev = [r.get("eval_process_peak_mib") for r in i["rounds"].values() if r.get("eval_process_peak_mib")]
        rows.append(f"<tr><th scope='row'>{names[c]}</th><td class='left'>{change[c]}</td><td>{i['demonstrations']}</td><td>{i['training_minutes']}</td><td class='left'>{ran[c]}</td><td>{i.get('train_process_peak_mib', '-'):,}</td>"
                    f"<td>{(format(max(ev), ',') if ev else '따로 재지 못함')}</td><td>{i.get('final_loss', '-')}</td></tr>")
    return "<table><thead><tr><th>조건</th><th>바꾼 한 요인</th><th>시범 수</th><th>학습 (분)</th><th>학습 때 같이 돈 것</th><th>학습 프로세스 최대 VRAM (MiB)</th><th>평가 프로세스 최대 VRAM (MiB)</th><th>마지막 loss</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def videos():
    out = []
    for line in (SUB / "videos/README.md").read_text().splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) > 7 and p[1].endswith(".mp4"):
            out.append(f"<tr><td class='left mono'>{e(p[1])}</td><td>{e(p[2])}</td><td>{e(p[3])}</td><td>{e(p[4])}</td><td>{'성공' if p[5] == 'success' else '실패'}</td></tr>")
    return "<table><thead><tr><th>파일</th><th>조건</th><th>task</th><th>seed</th><th>결과</th></tr></thead><tbody>" + "".join(out) + "</tbody></table>"


FIGS = [
    ("fig1_success_by_task.png", "그림 1. task별 성공률", "바꾼 두 task(T4, T7)에서만 크게 오르고 나머지 8개는 거의 그대로다. 오차 막대는 반복 평가가 2회 이상 쌓인 task에만 그린다."),
    ("fig2_failure_stages.png", "그림 2. 실패 단계", "배치·조작 단계 실패가 67 → 20회로 줄었다(T4 서랍 25 → 1, T7 29 → 2). 남은 실패의 3분의 2는 파지다."),
    ("fig3_T4_release.png", "그림 3. T4: 손을 놓는 순간의 서랍 열림", "정책은 시범이 놓는 지점 근처에서 놓는다. baseline 시범은 13.5cm에서 놓아 기준 11.5cm와의 여유가 2cm뿐이고, 정책의 흩어짐이 그 여유보다 크다. 시범을 19.6cm까지 당기게 하면 같은 흩어짐으로도 기준을 넘는다."),
    ("fig4_T7_first_pull.png", "그림 4. T7: 첫 서랍 당김", "baseline 정책은 50회 중 36회 손잡이가 미끄러졌다. 잡는 위치가 손잡이 중심에서 +2.2cm보다 왼쪽이면 14/14 버티고, 아니면 36/36 미끄러진다. 시범의 잡는 점을 걸리지 않는 구역으로 옮기면 미끄러짐이 사라진다."),
    ("fig8_T7_grasp_map.png", "그림 5. T7 손잡이 잡는 위치 지도 (오라클 탐침)", "조교 오라클이 잡는 점은 손가락이 손잡이 받침에 걸리는 구역 안에 있다. 오라클은 정확해서 그래도 당기지만, 그 시범을 배운 정책은 걸리는 구역에서 미끄러진다."),
    ("fig5_H1_replan.png", "그림 6. H1 (기각): 재계획 주기 50 → 10", "같은 모델·같은 seed에서 더 자주 다시 계획해도 파지 task가 오르지 않았다."),
    ("fig6_position_tracking_and_probe.png", "그림 7. 남은 한계의 원인: 모델의 첫 예측과 선형 탐침", "첫 화면만 넣었을 때 모델이 잡으려는 위치는 병의 좌우 위치를 0.2만 따라간다(학습에 쓴 장면에서도). 그런데 같은 화면의 고정된 시각 특징에서는 병 위치가 0.7cm 오차로 읽힌다. 정보는 입력에 있고 행동 부분이 쓰지 않는다."),
    ("fig7_tolerance_maps_H4_H6.png", "그림 8. H4·H6 (시험에서 중단): 오라클 허용 폭", "잡는 방식을 바꾸는 두 가설은 수집 전에 오라클로 허용 폭을 재 보니 기존 방식이 이미 더 넓었다."),
]

b, c = C["baseline"]["complete_rounds"], C["combo"]["complete_rounds"]
figs_html = "".join(f"<figure><img src='figures/{f}' alt='{e(t)}' loading='lazy'><figcaption><strong>{e(t)}</strong> {e(cap)}</figcaption></figure>" for f, t, cap in FIGS)

page = f"""<title>RB-Y1 SmolVLA 실험 결과</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* layout: one reading column of a lab report; the two headline numbers first, then tables and figures in the order of the argument */
:root {{
  --paper: #fbfbf9; --ink: #1c2128; --muted: #5b6470; --rule: #d9dde3; --panel: #ffffff; --figure: #ffffff;
  --accent: #1f6feb; --good: #1a7f37; --bad: #b3261e; --hold: #9a6700; --base: #6e7781;
  --sans: "IBM Plex Sans KR", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --paper: #14171c; --ink: #e6e9ee; --muted: #9aa4b1; --rule: #2e353f; --panel: #1b2027; --figure: #f4f5f7; --accent: #6ea8ff; --good: #5fc27a; --bad: #ff8a80; --hold: #e3b341; --base: #9aa4b1; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --paper: #14171c; --ink: #e6e9ee; --muted: #9aa4b1; --rule: #2e353f; --panel: #1b2027; --figure: #f4f5f7; --accent: #6ea8ff; --good: #5fc27a; --bad: #ff8a80; --hold: #e3b341; --base: #9aa4b1; color-scheme: dark }}
body {{ background: var(--paper); color: var(--ink); font-family: var(--sans); font-size: 15px; line-height: 1.65; }}
main {{ max-width: 1060px; margin: 0 auto; padding-block: 2.2rem 4rem; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); display: flex; flex-direction: column; gap: 2.4rem; }}
h1 {{ font-size: 1.7rem; font-weight: 600; line-height: 1.3; margin: 0; text-wrap: balance; }}
h2 {{ font-size: 1.15rem; font-weight: 600; margin: 0 0 .7rem; padding-bottom: .35rem; border-bottom: 1px solid var(--rule); }}
p {{ margin: 0 0 .7rem; max-width: 72ch; }} ul {{ margin: 0; padding-left: 1.2rem; max-width: 76ch; }} li {{ margin-bottom: .3rem; }}
.lede {{ color: var(--muted); max-width: 70ch; margin-top: .5rem; }}
.headline {{ display: flex; flex-wrap: wrap; gap: 1.2rem 2.6rem; align-items: baseline; margin-top: 1.2rem; }}
.headline div {{ min-width: 0; }}
.big {{ font-family: var(--mono); font-size: 2.5rem; font-weight: 500; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.big.final {{ color: var(--accent); }} .big.base {{ color: var(--base); }}
.cap {{ font-size: .82rem; color: var(--muted); }}
.arrow {{ font-size: 1.6rem; color: var(--muted); }}
.scroll {{ overflow-x: auto; border: 1px solid var(--rule); background: var(--panel); border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; font-size: .86rem; font-variant-numeric: tabular-nums; }}
th, td {{ padding: .42rem .6rem; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }}
thead th {{ font-weight: 600; color: var(--muted); font-size: .78rem; text-align: right; }}
tbody th {{ text-align: left; font-weight: 500; }} td.left, th:first-child, thead th:nth-child(2) {{ text-align: left; }}
td.left {{ white-space: normal; min-width: 14rem; }} td.tag {{ text-align: left; font-family: var(--mono); font-size: .78rem; color: var(--muted); }}
tr.mean td, tr.mean th {{ background: color-mix(in srgb, var(--accent) 7%, transparent); }}
.strong {{ font-weight: 600; }} .sd {{ color: var(--muted); }} .mono {{ font-family: var(--mono); font-size: .8rem; }}
tbody tr:last-child td, tbody tr:last-child th {{ border-bottom: 0; }}
.verdict {{ display: inline-block; padding: .05rem .5rem; border-radius: 999px; font-size: .78rem; font-weight: 600; border: 1px solid currentColor; }}
.v-ok {{ color: var(--good); }} .v-no {{ color: var(--bad); }} .v-stop {{ color: var(--hold); }} .v-final {{ color: var(--accent); }}
figure {{ margin: 0 0 1.6rem; }} figure img {{ display: block; width: 100%; height: auto; background: var(--figure); border: 1px solid var(--rule); border-radius: 4px; }}
figcaption {{ font-size: .86rem; color: var(--muted); margin-top: .5rem; max-width: 80ch; }} figcaption strong {{ color: var(--ink); font-weight: 600; margin-right: .3rem; }}
.note {{ font-size: .84rem; color: var(--muted); }}
</style>
<main>
<header>
  <h1>RB-Y1 SmolVLA 성공률 향상 연구: 실험 결과 모음</h1>
  <p class="lede">오라클 시범으로 미세조정한 SmolVLA가 T1~T10에서 왜 자주 실패하는지 진단하고, 그 원인을 겨냥해 성공률을 올린 실험의 표와 그림입니다. 공개 seed 100000~100049, task당 50회, success_original 기준입니다.</p>
  <div class="headline">
    <div><div class="big base">{pct(b)}</div><div class="cap">baseline · {rounds_note(b)}</div></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div><div class="big final">{pct(c)}</div><div class="cap">최종 모델 (T4·T7 시범 변경) · {rounds_note(c)}</div></div>
  </div>
  <p class="note" style="margin-top:.9rem">표와 그림은 {e(R['generated'])}에 저장된 평가 기록에서 만들었습니다. 반복 평가(baseline r2·r3, 최종 모델 r2·r3)가 끝나면 평균 ± 표준편차로 바뀝니다.</p>
</header>

<section>
  <h2>진단과 처방</h2>
  <ul>
    <li><strong>진단.</strong> 오라클 시범은 성공 기준을 아슬아슬하게만 넘긴다. 미세조정한 정책은 시범을 수 cm 오차로 따라 하므로, 여유가 얇은 곳에서 기준 아래로 떨어진다.</li>
    <li><strong>처방.</strong> 시범 수(500개)와 학습 설정은 그대로 두고 두 task의 시범에 여유를 준다. T4는 서랍을 0.14 → 0.20m 당기고, T7은 손잡이를 손가락이 걸리지 않는 5.5cm 옆에서 잡는다.</li>
    <li><strong>남은 한계.</strong> 남은 실패의 3분의 2는 파지다. 모델은 첫 예측부터 물체의 좌우 위치를 0.2만큼만 따라가는데, 그 위치 정보는 입력 특징에 들어 있다. 시범 수를 늘리거나 잡는 방식을 바꾸는 것으로는 풀리지 않았다.</li>
  </ul>
</section>

<section>
  <h2>가설과 판정</h2>
  <div class="scroll"><table>
    <thead><tr><th>가설</th><th>바꾼 한 요인</th><th>결과</th><th>판정</th></tr></thead>
    <tbody>
      <tr><th scope="row">H1</th><td class="left">추론 재계획 주기 50 → 10</td><td class="left">대상 5개 task 113 → 98회</td><td><span class="verdict v-no">기각</span></td></tr>
      <tr><th scope="row">H2</th><td class="left">T4 시범의 서랍 당김 0.14 → 0.20m</td><td class="left">T4 24 → 49/50</td><td><span class="verdict v-ok">지지</span></td></tr>
      <tr><th scope="row">H3</th><td class="left">T7 시범의 손잡이 잡는 위치 +5.5cm</td><td class="left">T7 11 → 27/50, 미끄러짐 36 → 0회</td><td><span class="verdict v-ok">지지</span></td></tr>
      <tr><th scope="row">H2+H3</th><td class="left">둘을 한 모델에 (최종 모델)</td><td class="left">325/500, T4 49, T7 35 (1차)</td><td><span class="verdict v-final">최종</span></td></tr>
      <tr><th scope="row">H4</th><td class="left">T10 캔 잡는 방향 90도</td><td class="left">오라클 허용 폭: 2.25cm 어긋남에서 기존 7/8, 새 방향 4/8</td><td><span class="verdict v-stop">시험에서 중단</span></td></tr>
      <tr><th scope="row">H5</th><td class="left">T3 시범 50 → 100개</td><td class="left">T3 13 → 13/50, 파지 실패 27 → 27</td><td><span class="verdict v-no">기각</span></td></tr>
      <tr><th scope="row">H6</th><td class="left">T2 그릇 테두리 무는 깊이 3 → 12mm</td><td class="left">오라클 허용 폭: 3mm 9/9, 12mm 5/9</td><td><span class="verdict v-stop">시험에서 중단</span></td></tr>
    </tbody></table></div>
  <p class="note" style="margin-top:.6rem">모든 가설은 결과를 보기 전에 판정 기준을 파일로 적어 두었습니다. H4·H6은 수집 전에 오라클로 허용 폭을 재는 관문에서 멈췄습니다.</p>
</section>

<section>
  <h2>task별 성공 횟수 (50회 중)</h2>
  <div class="scroll">{task_table()}</div>
</section>

<section>
  <h2>실패 단계 (접근 / 파지 / 운반 / 배치·조작 / 시간 초과)</h2>
  <div class="scroll">{stage_table()}</div>
</section>

<section>
  <h2>조건별 시범 수, 학습 시간, VRAM</h2>
  <div class="scroll">{cond_table()}</div>
  <p class="note" style="margin-top:.6rem">모든 조건은 lerobot/smolvla_base에서 시작해 seed 1000, 25,000 step, batch 16, checkpoints/last를 씁니다. VRAM은 nvidia-smi로 잰 프로세스 최대값이고 한도는 16GB입니다. 학습 시간이 baseline보다 긴 조건은 평가·수집과 같이 돌았기 때문이며 학습량은 같습니다.</p>
</section>

<section>
  <h2>그림</h2>
  {figs_html}
</section>

<section>
  <h2>남은 한계에 대한 진단 네 가지</h2>
  <div class="scroll"><table>
    <thead><tr><th>진단</th><th>방법</th><th>결과</th></tr></thead>
    <tbody>
      <tr><th scope="row">모델의 첫 예측</th><td class="left">시범의 첫 화면을 넣고 예측한 잡는 위치를 병 위치와 비교</td><td class="left">좌우 기울기 0.21(학습 장면), 0.12(못 본 장면). 앞뒤는 0.73, 0.51. 15,000 step 이후 평평</td></tr>
      <tr><th scope="row">선형 탐침</th><td class="left">고정된 시각 특징에서 병 위치를 선형으로 읽기 (5겹 교차 검증)</td><td class="left">왼손목 카메라 토큰에서 x 0.78cm, y 0.69cm 오차. 행동 부분에 넘어가는 층에서도 같음</td></tr>
      <tr><th scope="row">손실 몫</th><td class="left">정규화한 action에서 좌우 2cm 차이의 크기</td><td class="left">차원당 0.0010~0.0012로 loss의 7~8%. 앞뒤 2cm는 그 5배</td></tr>
      <tr><th scope="row">이어 학습</th><td class="left">baseline에서 T3 시범 50개만 3,000 step 더 학습</td><td class="left">학습 장면 좌우 기울기 0.21 → 0.49, 못 본 장면 0.12 → 0.22 (정규화를 baseline과 같게 둔 실행). 절반쯤 배우고 일반화는 약함</td></tr>
    </tbody></table></div>
</section>

<section>
  <h2>대표 영상 목록</h2>
  <p class="note">영상 파일은 이 페이지에 넣지 않았습니다. 파일명은 조건_task_seed_결과 순서입니다. T4의 seed 100000은 baseline 실패와 최종 모델 성공이 같은 seed입니다.</p>
  <div class="scroll">{videos()}</div>
</section>

<section>
  <h2>평가 조건에 대한 기록</h2>
  <ul>
    <li>평가 환경(장면, 로봇 asset, 카메라 3대, 15fps, success_original, eval_horizons.json)과 평가 코드는 바꾸지 않았다. 바꾼 코드는 오라클의 환경변수 스위치뿐이고 기본값은 조교 오라클과 비트 단위로 같다.</li>
    <li>학습 시범은 seed 0부터 순서대로이며 평가 seed(100000번대)는 쓰지 않았다. task당 50개(H5만 T3 100개).</li>
    <li>2026-12-05에 NVIDIA 드라이버가 580.178.04에서 580.196.07로 바뀌었다. 같은 장면을 다시 찍어 상태·행동이 비트 단위로 같고 카메라 화면 차이가 변경 전끼리의 차이(평균 0.5~2.5/255)와 같음을 확인했다. 재부팅 직후 첫 실행만 로봇이 그려지지 않아 그 평가 1개는 버리고, 이후 task별 화면 검증을 통과한 뒤에만 평가를 시작한다.</li>
  </ul>
</section>
</main>
"""
(PAGE / "index.html").write_text(page)
print("wrote", PAGE / "index.html", len(page), "bytes;", len(list((PAGE / 'figures').glob('*.png'))), "figures")
