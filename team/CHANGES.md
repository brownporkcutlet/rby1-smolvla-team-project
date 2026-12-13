# 수업 저장소 대비 변경분 (cailab-hy/lightwheel_rby1_transfer `main` 6e869d5 기준)

```
 vla_lab/scripts/oracle.py | 187 ++++++++++++++++++++++++++++++++++++++++------
 team/                     | (새 폴더: 스크립트, 결과, 기록, 재현 안내)
```

- 바뀐 조교 코드는 `vla_lab/scripts/oracle.py` 하나뿐이다. 평가 코드(`eval_smolvla.py`, `sim_env.py`, 성공 판정, `eval_seeds/`, `eval_horizons.json`), 조교 학습 스크립트, lerobot 은 건드리지 않았다.
- oracle.py 에 더한 것은 전부 환경변수 스위치이고, 변수를 주지 않으면 조교 오라클과 같은 시범이 나온다(스위치마다 seed 0 시범이 baseline 시범과 상태·행동·손 자세 비트 단위 동일함을 확인).
- 학습에서 바꾼 것은 `team/scripts/train_screen.py`(조교 학습 래퍼의 사본)에 있다. 환경변수가 없으면 lerobot 원래 경로 그대로다.

## oracle.py 에 더한 것 (모두 기본값에서는 동작이 바뀌지 않는 스위치)

- T4 pull distance from ORACLE_T4_PULL (default 0.14, unchanged behaviour)
- T7 handle grasp offset from ORACLE_T7_GRASP_DY/DZ (default 0, unchanged behaviour)
- T7 drawer pull from ORACLE_T7_PULL (default 0.225, unchanged behaviour)
- optional joint-space return to the baseline arm posture after the T7 drawer (default off)
- T10 can grasp direction from ORACLE_T10_GRASP_AXIS (default x, unchanged behaviour)
- T2 rim bite depth from ORACLE_T2_GRASP_DEPTH (default 0.003, unchanged behaviour)
- optional recovery stand-by from ORACLE_RECOVER_TASKS (default off, unchanged behaviour)
- switches for H8 (T1 place target), H9 (T2 hand), H10 (T5 pull angle / insert offset), H11 (T9 push depth); defaults unchanged
- T5 push mode 'finger' from ORACLE_T5_PUSH_MODE; default 'post' unchanged
- T9 push hold time as a switch (ORACLE_T9_PUSH_SETTLE, default 1.5 s = unchanged)

## 환경변수 스위치

**최종 모델(F12)의 시범에 쓴 것은 아래 표의 위 네 줄(T4, T7)뿐이다.** 나머지는 진단·기각된 실험에서만 썼다.

| 변수 | 기본값 (조교 오라클) | 실험에서 쓴 값 | 뜻 | 쓰인 곳 |
|---|---|---|---|---|
| `ORACLE_T4_PULL` | 0.14 | 0.20 | T4 에서 서랍을 당기는 거리(m) | H2, **최종 모델** |
| `ORACLE_T7_GRASP_DY` | 0.0 | 0.055 | T7 에서 손잡이를 잡는 점의 좌우 이동(m) | H3, **최종 모델** |
| `ORACLE_T7_PULL` | 0.225 | 0.200 | T7 에서 서랍을 당기는 거리(m) | H3, **최종 모델** |
| `ORACLE_T7_POST_DRAWER_RESET` | 0 | 1 | 서랍을 연 뒤 기준 관절 자세로 돌아가는 동작 추가 | H3, **최종 모델** |
| `ORACLE_T7_GRASP_DZ` | 0.0 | 0 | 같은 점의 높이 이동(m) | 탐침에서만 0 이 아닌 값 |
| `ORACLE_T9_PUSH_EXTRA` | 0.012 | 0.016 | T9 에서 서랍을 미는 명령의 추가 깊이(m) | F8 (지지), F11 (기각). 최종 모델에는 없음 |
| `ORACLE_T9_PUSH_SETTLE`, `ORACLE_T9_BACK_FIRST` | 1.5, 0.0 | 기본값 | T9 에서 미는 자세 유지 시간(s), 물러나는 방식 | 스위치만 추가, 학습에 쓰지 않음 |
| `ORACLE_T1_PLACE_DX`, `ORACLE_T1_PLACE_DY` | 0.0 | 0.036, -0.006 | T1 놓는 목표 이동(m) | F7 (M3 시범) |
| `ORACLE_T2_GRASP_DEPTH` | 0.003 | 0.012, 0.006 | T2 그릇 테두리를 무는 깊이(m) | H6 (사전 시험에서 중단), F7 (0.006) |
| `ORACLE_T2_HAND` | ready | - | T2 잡는 손 자세 | 오라클 시험에서만 |
| `ORACLE_T5_PUSH_MODE`, `ORACLE_T5_FINGER_INS` | post, -0.0305 | finger, -0.0255 | T5 문을 미는 방식 | F7 (M3 시범) |
| `ORACLE_T5_PULL_DEG`, `ORACLE_T5_INSERT_OFF`, `ORACLE_T5_PROBE_*`, `ORACLE_T5_FINGER_PUSH`, `ORACLE_T5_FINGER_TARGET_DEG` | 9, 0.026, 0, -0.045, 70 | - | T5 탐침용 | 오라클 시험에서만 |
| `ORACLE_T10_GRASP_AXIS` | x | y | T10 캔을 잡을 때 손가락이 닫히는 방향 | H4 (사전 시험에서 중단) |
| `ORACLE_RECOVER_TASKS` 외 `ORACLE_RECOVER_*` | "" (끔) | T3 | 어긋난 뒤 바로잡는 시범 | H7 (진단용) |

## 학습 쪽 변경 (`team/scripts/train_screen.py`)

| 설정 | 조교 기본 | 최종 모델(F12) |
|---|---|---|
| `--policy.train_expert_only` | true (행동 expert 만 학습) | **false** (VLM 까지 학습, 학습 파라미터 316M) |
| loss | flow matching | flow matching + **15.369 × 두 손끝 위치 오차 제곱 평균(m²)** (`FK_LOSS_WEIGHT`, `FK_TABLE_FILE`) |
| step 수 / 학습률 decay | 25,000 / 25,000 | **100,000 / 100,000** (warm-up 1,000, 최고 1e-4, 최저 2.5e-6 은 그대로). 비교 조건 F10 은 50,000 / 50,000 |
| VRAM 상한(`--max-vram-gb`) | 7.0 | 9.5 (실제 최대 torch reserved 8.01GB, nvidia-smi 8,508MiB) |
| batch, seed, 체크포인트 | 16, 1000, last | 그대로 |

실험 조건에서만 쓰는 스위치(기본값은 꺼짐, 최종 모델에는 없음): `HIDE_STATE_DIMS` (F15, 손가락 벌림 관측 2칸 가리기), `UNFREEZE_VISION_LAST` (F16, 시각 인코더 마지막 N 층 학습).

## 참고

- `team/scripts/` 의 스크립트는 우리가 실제로 돌린 기록이며 `~/vla_lab_runs`, `~/datasets/vla_lab*` 폴더 구조를 가정한다. 재현용 명령은 `team/README.md` 에 따로 적었다.
- `team/model/pretrained_model/model.safetensors` 는 Git LFS 로 저장했다.
- 저장소 첫 화면 `README.md` 맨 위에 팀 프로젝트 안내 문단(team/README.md, team/eval_command.txt 로 가는 링크)을 더했다. 수업 README 본문은 그대로다.
