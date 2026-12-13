# NVIDIA 드라이버 변경(2026-12-05) 전후 조건 동일성 확인

## 경과
- 2026-12-05 06:37: 우분투 자동 업데이트(unattended-upgrade)가 NVIDIA 패키지를 580.178.04 → 580.196.07 로 올림. 커널 모듈은 재부팅 전까지 580.178.04 그대로라 `nvidia-smi` 가 실패하고, 새 시뮬레이터는 RTX 장치를 만들지 못함(09:01 시험: "No device could be created", 호환 모드).
- 그 전에 시작해 돌고 있던 평가(eval_combo_r1 T5 05:52~08:53, T9 02:49~09:06)는 시작 때 읽은 예전 라이브러리로 끝까지 돌았다. 결합 모델 r1 과 그 이전의 모든 평가·수집·학습은 드라이버 580.178.04 로 수행됐다.
- 09:26경 사용자가 재부팅. 이후 커널 모듈·라이브러리 모두 580.196.07. `apt-mark showhold` 는 비어 있음(패키지 고정 안 됨).
- 06:37~재부팅 사이에는 새 평가·수집·학습을 시작하지 않았다(평가 한 칸이 08:53부터 비어 있었음).

## 같은 장면 다시 찍어 비교 (T10 seed 0, 기본 오라클, `scripts/driver_change_check.py`)
- 상태·행동·손 자세: 616프레임 전부 비트 단위 동일(변경 전 12-04 14:23 기록 대 재부팅 뒤 기록).
- 카메라 화면, 평균 절대 픽셀 차이(0~255) / 8 넘게 다른 픽셀 비율 / 화면 평균 밝기 차이:

| 비교 | 정면 | 왼손목 | 오른손목 |
|---|---|---|---|
| 변경 전끼리: T10 seed 0, 12-04 두 번, 0번 프레임 | 0.78 / 0.12% / 0.28 | 0.72 / 0.11% / 0.11 | 2.38 / 4.62% / 0.08 |
| 변경 전끼리: T4 seed 0, 12-03 두 번, 0번 프레임 | 2.53 / 4.92% / 0.41 | 0.75 / 0.10% / 0.10 | 1.10 / 1.02% / 0.36 |
| 변경 전 vs 재부팅 직후 첫 실행(09:31), 0번 프레임 | 15.01 / 37.2% / 12.2 | 31.48 / 69.7% / 30.7 | 29.38 / 61.1% / 28.6 |
| 변경 전 vs 재부팅 직후 첫 실행, 10프레임마다 전체 | 17.53 / 39.0% / 15.2 | 26.79 / 63.1% / 26.4 | 26.97 / 60.7% / 26.6 |
| 변경 전 vs 재부팅 뒤 두 번째 실행(09:36), 0번·300번 프레임 | 2.31, 0.96 / - / 0.4, 0.1 | 0.69, 1.43 / - / 0.1, 0.2 | 2.37, 0.94 / - / 0.1, 0.1 |

- 첫 실행의 화면: 탁자와 물체는 같은 자리인데 로봇의 팔·손가락·몸체가 그려지지 않았다(손바닥 일부만 보임). 원인은 확정하지 못했다(드라이버가 바뀐 뒤 렌더러가 캐시를 다시 만드는 첫 실행으로 추정).
- 두 번째 실행부터는 변경 전끼리의 차이와 같은 수준이다. **드라이버 580.196.07 의 화면은 580.178.04 와 구별되지 않는다.**

## 조치
- 재부팅 직후(09:29) 시작된 eval_baseline_r2 T7 은 첫 시뮬레이터 실행이라 09:37 에 중단했고 결과로 쓰지 않는다(부분 출력은 eval_baseline_r2_partial 로 옮겨짐). 다시 돌린다.
- task 별 화면 검증(`scripts/render_guard.sh`, `render_guard.py`): 부팅·드라이버 버전마다 한 번, task 별로 seed 0 시범을 찍어 baseline 데이터의 같은 seed 영상(드라이버 580.178.04 로 기록)과 3개 카메라 x 3개 프레임을 비교한다.
  평균 절대 차이가 6 미만이면 통과(영상 압축만으로 1~3, 로봇이 빠지면 15~34). 통과한 task 만 평가 관리 스크립트(v5)가 시작한다. 결과는 아래 "검증 기록"과 `logs/render_guard.log`.
- 검증기의 확인: 잘못 그려진 첫 실행은 33.6 으로 불합격, 두 번째 실행은 2.7, 변경 전 기록은 2.9 로 합격.

## 검증 기록 (render_guard.log 에서)
부팅 b88116a9, 드라이버 580.196.07. 10개 task 모두 첫 시도에 통과(가장 큰 차이 2.5~3.5, 기준 6 미만).

- 2026-12-05 09:42:15 start (pid 14382): boot b88116a9, driver 580.196.07, tasks T7 T10 T3 T2 T9 T1 T8 T5 T6 T4
- 2026-12-05 09:45:05 try 1: RENDER T7 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 3.3 (limit 6.0)
- 2026-12-05 09:48:03 try 1: RENDER T10 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.9 (limit 6.0)
- 2026-12-05 09:49:52 try 1: RENDER T3 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.8 (limit 6.0)
- 2026-12-05 09:51:14 try 1: RENDER T2 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 3.5 (limit 6.0)
- 2026-12-05 09:57:53 try 1: RENDER T9 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.5 (limit 6.0)
- 2026-12-05 10:00:21 try 1: RENDER T1 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.9 (limit 6.0)
- 2026-12-05 10:02:58 try 1: RENDER T8 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.8 (limit 6.0)
- 2026-12-05 10:07:09 try 1: RENDER T5 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.0 (limit 6.0)
- 2026-12-05 10:07:43 try 1: RENDER T6 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 3.1 (limit 6.0)
- 2026-12-05 10:08:19 try 1: RENDER T4 seed 0 (baseline episode 0, actions identical): SAME; largest mean abs difference 2.0 (limit 6.0)
- 2026-12-05 10:08:19 done
