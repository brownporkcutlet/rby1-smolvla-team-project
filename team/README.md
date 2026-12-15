# RB-Y1 SmolVLA 성공률 향상 연구 — 재현 안내

> 최종 모델은 **F18** 입니다 (2026-12-15 에 F12 에서 교체, 아래 0절). 수치는 공개 seed 100000~100049, task 당 50회입니다.
> 팀원: 김민표, 정우진

기준 코드: [cailab-hy/lightwheel_rby1_transfer](https://github.com/cailab-hy/lightwheel_rby1_transfer) `main` (commit `6e869d5`).
이 저장소의 `main` 은 그 위에 (1) `vla_lab/scripts/oracle.py` 에 환경변수 스위치를 더했고(기본값은 조교 오라클과 동일),
(2) `team/` 폴더를 더했습니다. 평가 환경·평가 코드(`eval_smolvla.py`, `sim_env.py`)·seed·horizon·성공 판정은 바꾸지 않았습니다.
lerobot 과 조교 학습 스크립트도 고치지 않았습니다(학습 래퍼의 사본 `team/scripts/train_screen.py` 를 따로 둡니다).

## 0. 최종 모델 F18 (2026-12-15 교체)

F12 에서 **T3 시범만 바꾼** 모델입니다. F12 의 1회차 실패 42회 중 18회가 T3 였고, 그중 13회가 병을 위에서 잡는 순간의 위치 오차(파지)였습니다.
그래서 T3 의 위에서 잡는 시범 100개를 **병을 옆에서 잡는 T3 시범 50개**(팀원 정우진이 만든 데이터)로 바꿨습니다.

- 학습 시범 **750개**: F12 의 800개에서 `$D/T3`, `T3_extra50` (위에서 잡기 100개)를 빼고 옆에서 잡기 T3 50개를 넣었습니다. task 당 100개 이하, 합계 1,000개 이하.
- 옆에서 잡기 T3 데이터: [woojin0104/isaaclab_lightwheel_smolvla](https://github.com/woojin0104/isaaclab_lightwheel_smolvla) 의 `datasets/T3_side_grasp` (commit `61f59e2`).
  LeRobot v3.0, RB-Y1 형식(15fps, 상태·행동 16차원, 카메라 3개), 50개, 15,415 프레임, layout seed 0~50 (18 제외, 평가 seed 는 쓰지 않음), 모두 `success_original` 성공.
  병합 전에 우리 데이터와 `fps`, `robot_type`, `features` 가 같은지 확인했습니다.
- 나머지는 F12 와 같습니다: `lerobot/smolvla_base` 에서 시작, 학습 seed 1000, batch 16, 100,000 step, `checkpoints/last`, `--policy.train_expert_only=false`, 손끝 위치 loss λ = 15.369. 추론 설정도 그대로입니다.
- 교체 기준은 학습 전에 정했습니다: 10개 합 471 이상 (F12 3회 평균 464.7 + 6). 결과 472 로 교체했습니다.

재현 (3절의 데이터에 더해서):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/woojin0104/isaaclab_lightwheel_smolvla $E/woojin_t3side
git -C $E/woojin_t3side sparse-checkout set datasets/T3_side_grasp
M=$E/merged/RBY1-T1-T10-f18-t3side750
./run_python.sh vla_lab/scripts/merge_datasets.py \
  --inputs $D/T1/oracle $E/T1_extra50/oracle $D/T2/oracle $E/T2_extra50/oracle $E/woojin_t3side/datasets/T3_side_grasp \
           $E/T4_pull20/oracle $D/T5/oracle $D/T6/oracle $E/T7_grasp55/oracle $E/T7g55_extra50/oracle $D/T8/oracle \
           $D/T9/oracle $E/T9_extra50/oracle $D/T10/oracle $E/T10_measure50/oracle \
  --output $M          # 750 episodes, 299,296 frames, 10 tasks
python team/scripts/fk_table.py $M ~/vla_lab_runs/fk_table_f18.npz
# 학습: 5절의 명령에서 FK_TABLE_FILE=~/vla_lab_runs/fk_table_f18.npz, --dataset.root=$M, --output_dir=~/vla_lab_runs/smolvla_f18 세 값만 바꿉니다.
```

우리 실행(F18): 100,000 step 에 772분 (평가와 같이 돌리지 않음), 학습 프로세스 VRAM 8,420MiB (nvidia-smi). 평가 프로세스 하나의 최대 VRAM 5,130MiB.
실제로 돌린 스크립트는 `team/scripts/f18_chain.sh` 입니다.

| task | F12 1회 | F12 2회 | F12 3회 | F12 평균 | F18 1회 | F18 2회 | **F18 평균** |
|---|---|---|---|---|---|---|---|
| T1 | 50 | 50 | 49 | 49.7 | 49 | 50 | **49.5** |
| T2 | 45 | 47 | 47 | 46.3 | 47 | 47 | **47.0** |
| T3 | 32 | 32 | 31 | 31.7 | 47 | 48 | **47.5** |
| T4 | 50 | 50 | 50 | 50.0 | 50 | 50 | **50.0** |
| T5 | 47 | 48 | 50 | 48.3 | 46 | 46 | **46.0** |
| T6 | 50 | 50 | 50 | 50.0 | 50 | 50 | **50.0** |
| T7 | 49 | 50 | 50 | 49.7 | 48 | 50 | **49.0** |
| T8 | 48 | 49 | 48 | 48.3 | 49 | 50 | **49.5** |
| T9 | 43 | 47 | 44 | 44.7 | 46 | 42 | **44.0** |
| T10 | 44 | 48 | 46 | 46.0 | 40 | 41 | **40.5** |
| 합계 (500회 중) | 458 | 471 | 465 | 464.7 (92.9% ± 1.3) | 472 | 474 | **473.0 (94.6% ± 0.3)** |

F18 은 2회 평가했습니다: 472, 474 (94.4%, 94.8%) → 평균 **94.6% ± 0.3**. ± 는 회차별 성공률의 표본 표준편차입니다 (F12 는 3회).
F18 의 1회차 실패 28회 = 파지 5, 운반 15, 배치·조작 7, 시간 초과 1 (F12 1회차 42회 = 19, 13, 8, 2). T3 실패는 18 → 3회, 그중 파지 실패는 13 → 0회입니다.
대가로 T10 이 40회로 내려갔습니다 (실패 10회 중 운반 중 놓침 9회). 옆에서 잡기 데이터를 만든 실험에서도 T9·T10 이 4~7회 줄었습니다. 표: `team/notes/results_f18.md`.

## 1. 무엇을 바꿨나

연구 질문: 오라클 시범으로 미세조정한 SmolVLA 는 왜 성공률이 낮은가.

진단한 원인은 하나로 묶으면 **"시범과 학습이 정책의 실행 오차(수 cm)를 견딜 만큼 충분하지 않다"** 입니다. 단계별로 한 요인씩 바꿔 확인했습니다.

| 단계 | 앞 단계에서 바꾼 한 요인 | 10개 task 성공 (500회 중) |
|---|---|---|
| baseline | 조교 오라클 시범 500개, 조교 학습 설정 그대로 | 280, 274 → 55.4% |
| 결합 (H2 + H3) | T4·T7 시범에 여유를 줌 (당김 거리, 잡는 위치) | 325, 322 → 64.7% |
| F2 | 행동 expert 만 학습 → VLM 까지 학습 (`train_expert_only=false`) | 354 (70.8%) |
| F3 | + 손끝 위치 loss (λ = 15.369) | 366 (73.2%) |
| F4 | 시범 500 → 700개 (T2·T3·T9·T10 을 100개씩) | 네 task 86 → 107 |
| F5 | (F3 에서) 학습량 25,000 → 50,000 step | 네 task 86 → 125 |
| F9 | (F4 에서) 시범 700 → 800개 (T1·T7 도 100개씩) | T1 + T7 78 → 88 |
| F10 | 시범 800개 + 50,000 step | 437 (87.4%) |
| F12 | (F10 에서) 학습량 50,000 → 100,000 step | 458 (91.6%), 3회 평균 464.7 (92.9% ± 1.3) |
| **F18 (최종 모델)** | **(F12 에서) T3 시범: 위에서 잡기 100개 → 옆에서 잡기 50개** | **472 (94.4%)**, 2회 평균 473.0 (94.6% ± 0.3) |

F12 의 내용 (최종 모델 F18 은 T3 시범만 다릅니다, 0절):

- 학습 시범 **800개** (T1, T2, T3, T7, T9, T10 은 100개씩, T4, T5, T6, T8 은 50개씩). task 당 100개 이하, 합계 1,000개 이하.
  layout seed 는 0~249 범위만 썼고 평가 seed(100000번대)는 쓰지 않았습니다.
- T4·T7 시범은 여유를 준 오라클(아래 3절), 나머지 8개 task 는 조교 오라클 그대로.
- 정책: `lerobot/smolvla_base` 에서 시작, 학습 seed 1000, batch 16, **100,000 step**, `checkpoints/last`.
  `--policy.train_expert_only=false` (VLM 까지 학습), 손끝 위치 loss λ = 15.369.
  학습률은 warm-up 1,000 step, 최고 1e-4, cosine decay 를 전체 step 수(100,000)에 맞춤, 최저 2.5e-6.
- 추론 설정은 바꾸지 않음(chunk 50, n_action_steps 50). 모델 구조도 그대로입니다(손끝 위치 loss 는 학습 때만 쓰는 항).

## 2. 환경

조교 매뉴얼(`vla_lab/docs/VLA_실습_lightwheel_SmolVLA.md`)의 설치 순서를 그대로 따릅니다. 확인:

```bash
./vla_lab/check_env.sh
```

우리 환경: Isaac Sim 5.1 / IsaacLab 2.3, lerobot v0.4.3, Python 3.11, torch 2.7.0+cu128, RTX 5000 Ada 16GB.
손끝 위치 표(`fk_table.py`)는 `pinocchio` 를 씁니다(수업 환경에 이미 들어 있는 것을 그대로 썼고 새로 설치한 패키지는 없습니다).

## 3. 데이터 수집 (정확한 명령)

모든 명령은 저장소 루트에서 실행합니다. `D=~/datasets/vla_lab`, `E=~/datasets/vla_lab_exp`.
수집기는 첫 시도만 쓰고, 오라클이 실패한 seed 는 버리고 다음 seed 로 넘어갑니다.

```bash
# (1) 조교 오라클 그대로, task 당 50개, seed 0 부터
for T in T1 T2 T3 T5 T6 T8 T9 T10; do
  ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0 --output $D/$T/oracle
  ./export_dataset.sh --output $D/$T/oracle --format rby1 --validate
done

# (2) T4: 당김 거리만 0.20m
ORACLE_T4_PULL=0.20 ./vla_lab/collect_oracle.sh --task T4 --num-demos 50 --seed-start 0 --output $E/T4_pull20/oracle
./export_dataset.sh --output $E/T4_pull20/oracle --format rby1 --validate

# (3) T7: 손잡이 잡는 위치 +5.5cm, 당김 0.200m, 서랍 뒤 기준 자세 복귀
T7SW="ORACLE_T7_GRASP_DY=0.055 ORACLE_T7_GRASP_DZ=0 ORACLE_T7_PULL=0.200 ORACLE_T7_POST_DRAWER_RESET=1"
env $T7SW ./vla_lab/collect_oracle.sh --task T7 --num-demos 50 --seed-start 0 --output $E/T7_grasp55/oracle
./export_dataset.sh --output $E/T7_grasp55/oracle --format rby1 --validate

# (4) 추가 50개씩 (같은 오라클, 겹치지 않는 seed)
./vla_lab/collect_oracle.sh --task T2  --num-demos 50 --seed-start 50  --output $E/T2_extra50/oracle
./vla_lab/collect_oracle.sh --task T3  --num-demos 50 --seed-start 55  --output $E/T3_extra50/oracle
./vla_lab/collect_oracle.sh --task T9  --num-demos 50 --seed-start 51  --output $E/T9_extra50/oracle
./vla_lab/collect_oracle.sh --task T10 --num-demos 50 --seed-start 51  --output $E/T10_measure50/oracle
./vla_lab/collect_oracle.sh --task T1  --num-demos 50 --seed-start 200 --output $E/T1_extra50/oracle
env $T7SW ./vla_lab/collect_oracle.sh --task T7 --num-demos 50 --seed-start 200 --output $E/T7g55_extra50/oracle
for N in T2_extra50 T3_extra50 T9_extra50 T10_measure50 T1_extra50 T7g55_extra50; do
  ./export_dataset.sh --output $E/$N/oracle --format rby1 --validate
done
```

우리가 얻은 것:

| 세트 | task | 오라클 | 시도 | 저장 | 쓴 seed 범위 | 오라클 실패 |
|---|---|---|---|---|---|---|
| `$D/T1` | T1 | 조교 | 51 | 50 | 0~50 | hold 1 |
| `T1_extra50` | T1 | 조교 | 50 | 50 | 200~249 | - |
| `$D/T2` | T2 | 조교 | 50 | 50 | 0~49 | - |
| `T2_extra50` | T2 | 조교 | 51 | 50 | 50~100 | latched_then_undone 1 |
| `$D/T3` | T3 | 조교 | 55 | 50 | 0~54 | hold 5 |
| `T3_extra50` | T3 | 조교 | 58 | 50 | 55~112 | hold 8 |
| `T4_pull20` | T4 | 당김 0.20m | 50 | 50 | 0~49 | - |
| `$D/T5` | T5 | 조교 | 50 | 50 | 0~49 | - |
| `$D/T6` | T6 | 조교 | 50 | 50 | 0~49 | - |
| `T7_grasp55` | T7 | 잡는 위치 +5.5cm | 50 | 50 | 0~49 | - |
| `T7g55_extra50` | T7 | 잡는 위치 +5.5cm | 50 | 50 | 200~249 | - |
| `$D/T8` | T8 | 조교 | 51 | 50 | 0~50 | latched_then_undone 1 |
| `$D/T9` | T9 | 조교 | 51 | 50 | 0~50 | hold 1 |
| `T9_extra50` | T9 | 조교 | 51 | 50 | 51~101 | hold 1 |
| `$D/T10` | T10 | 조교 | 51 | 50 | 0~50 | hold 1 |
| `T10_measure50` | T10 | 조교 | 51 | 50 | 51~101 | hold 1 |

합계 800개, 318,128 프레임(15fps).

## 4. 병합과 손끝 위치 표

```bash
M=$E/merged/RBY1-T1-T10-demo800
./run_python.sh vla_lab/scripts/merge_datasets.py \
  --inputs $D/T1/oracle $E/T1_extra50/oracle $D/T2/oracle $E/T2_extra50/oracle $D/T3/oracle $E/T3_extra50/oracle \
           $E/T4_pull20/oracle $D/T5/oracle $D/T6/oracle $E/T7_grasp55/oracle $E/T7g55_extra50/oracle $D/T8/oracle \
           $D/T9/oracle $E/T9_extra50/oracle $D/T10/oracle $E/T10_measure50/oracle \
  --output $M

# 각 프레임의 목표 관절값에서 두 손끝 위치의 Jacobian 표 (학습 loss 에서만 씀)
python team/scripts/fk_table.py $M ~/vla_lab_runs/fk_table_demo800.npz
```

## 5. 학습

조교 학습 래퍼(`vla_lab/scripts/train_smolvla.py`)와 같은 일을 하는 사본 `team/scripts/train_screen.py` 로 실행합니다.
환경변수 `FK_LOSS_WEIGHT`, `FK_TABLE_FILE` 이 있을 때만 flow matching loss 에 `λ × (두 손끝 위치 오차 제곱 평균, m²)` 을 더합니다.
lerobot 코드는 고치지 않고, 실행 시점에 두 메서드를 감쌉니다. 모델·추론·평가 경로는 그대로입니다.

```bash
FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=~/vla_lab_runs/fk_table_demo800.npz \
python vla_lab/scripts/vram_monitor.py --out ~/vla_lab_runs/vram_train_f12.csv -- \
./run_python.sh team/scripts/train_screen.py --max-vram-gb 9.5 -- \
  --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.train_expert_only=false --policy.scheduler_decay_steps=100000 \
  --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root=$M \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
  --batch_size=16 --steps=100000 --save_freq=100000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
  --output_dir=~/vla_lab_runs/smolvla_f12
```

우리 실행(F12): 100,000 step 에 984분(평가 한 개와 GPU 를 나눠 씀), 마지막 loss 0.005, 학습 가능한 파라미터 316M.
학습 프로세스 VRAM: torch reserved 최대 8.01GB, nvidia-smi 로 8,508MiB. 같은 GPU 에서 평가를 함께 돌린 동안 GPU 전체 최대 13,731MiB(16GB 이하).
비교 조건 F10 은 `--steps`, `--save_freq`, `--policy.scheduler_decay_steps` 세 값만 50000 인 같은 명령입니다(426분, 학습 프로세스 8,420MiB, 마지막 loss 0.008).
F10 과 F12 는 따로 처음부터 학습한 두 실행이고, 둘 다 마지막 체크포인트(`checkpoints/last`)를 씁니다.

### (실험 조건, 최종 모델에는 없음) 손가락 벌림 관측 가리기: `HIDE_STATE_DIMS`, 시각 인코더 일부 학습: `UNFREEZE_VISION_LAST`

F15 조건에서만 씁니다. 환경변수 `HIDE_STATE_DIMS=14,15` 가 있으면 `team/scripts/train_screen.py` 가 lerobot 이 만든 전처리기의
정규화 통계에서 `observation.state` 14 · 15번 칸(오른손 · 왼손 손가락 벌림)의 표준편차를 무한대로 바꿉니다. 그러면 `(x − 평균) / 표준편차 = 0` 이 되어
정책은 이 두 칸을 항상 0 으로 봅니다. 이 통계는 `pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors` 로 모델과 함께 저장되고
평가 스크립트가 그대로 읽으므로, 평가 코드와 평가 명령은 바뀌지 않습니다. 팔 관절 14칸, 행동 16칸(그리퍼 명령 포함), 이미지, 언어 입력은 그대로입니다
(`team/scripts/f15_cpu_check.py` 가 값으로 확인). 환경변수가 없으면 아무것도 바뀌지 않습니다.

F16 조건에서만 쓰는 `UNFREEZE_VISION_LAST=N` 은 얼려 둔 시각 인코더(12층)의 마지막 N 층과 마지막 정규화 층만 학습 대상으로 풉니다.
16GB 안에서 평가 하나와 함께 돌릴 수 있었던 것은 N=1 뿐이었습니다(학습 파라미터 316.3M → 323.4M, 학습 프로세스 9,666MiB; N=2 · 4 는 메모리 부족).

## 6. 평가

```bash
git lfs install && git lfs pull     # team/model/pretrained_model/model.safetensors (Git LFS, 907MB)
./vla_lab/eval_smolvla.sh --policy-path "$(pwd)/team/model/pretrained_model" --output <EVAL_DIR> --n-action-steps 50
```

- 최종 모델은 이 저장소의 `team/model/pretrained_model/` 에 있습니다(`pretrained_model` 폴더만, 865MB, `training_state` 없음). `model.safetensors` 는 Git LFS 로 저장했으므로 `git lfs pull` 이 필요합니다. 체크섬은 `team/model/SHA256SUMS.txt`.
- 같은 명령과 설명이 `team/eval_command.txt` 에 있습니다. 평가 코드는 수업 저장소 그대로이므로, 수업 저장소 checkout 에서 모델 폴더의 절대 경로를 주어도 됩니다.
- `train_config.json` 의 `dataset.root`, `output_dir` 두 값만 자리표시(`<DATASET_ROOT>`, `<OUTPUT_DIR>`)로 바꿨습니다. 평가에는 쓰이지 않습니다.
- 공개 seed 100000~100049, task 당 50회, `success_original`, `eval_horizons.json` 그대로.
- 평가 프로세스 하나의 최대 VRAM: F18 5,130MiB, F12 5,239MiB (nvidia-smi).

## 7. 결과

| task | baseline (2회 평균) | 결합 (2회 평균) | F3 | F10 (1회차) | **F12 (1회차)** |
|---|---|---|---|---|---|
| T1 | 38.5 | 37.5 | 40 | 49 | **50** |
| T2 | 25.0 | 25.5 | 31 | 41 | **45** |
| T3 | 12.0 | 8.0 | 24 | 25 | **32** |
| T4 | 24.0 | 49.5 | 50 | 50 | **50** |
| T5 | 43.0 | 44.0 | 49 | 45 | **47** |
| T6 | 49.5 | 49.0 | 50 | 50 | **50** |
| T7 | 13.0 | 33.5 | 41 | 46 | **49** |
| T8 | 41.5 | 40.5 | 50 | 48 | **48** |
| T9 | 22.0 | 25.5 | 15 | 47 | **43** |
| T10 | 8.5 | 10.5 | 16 | 36 | **44** |
| 합계 (500회 중) | 277.0 (55.4%) | 323.5 (64.7%) | 366 (73.2%) | 437 (87.4%) | **458 (91.6%)** |

F12 는 1회 평가에서 가장 높았던 모델을 고른 것이라, 반복 평가에서는 조금 내려갈 수 있습니다: 2회차 471, 3회차 465 → 3회 평균 464.7 = 92.9% ± 1.3 (표본 표준편차).
F12 의 1회차 실패 42회는 파지 19, 운반 13, 배치·조작 8, 시간 초과 2 입니다(F10: 63회 = 34, 20, 9, 0). 내려간 task 는 T9 하나입니다(47 → 43).
F12 의 task 별·회차별 성공 수와 실패 분류는 `team/notes/results_f12_rounds.md`, 실험별 예측·판정 기록은 `team/notes/predictions_*.md` 에 있습니다.

## 8. 기각되거나 중단된 가설도 포함한 전체 실험 목록

| 이름 | 바꾼 한 요인 | 결과 | 판정 |
|---|---|---|---|
| H1 | 추론 재계획 주기 50 → 10 | 8개 task 226 → 196 | 기각 |
| H13 | (F10 에서) 추론 재계획 주기 50 → 40 | T3 25 → 27, T10 36 → 34 (합 61 → 61, 기준 67) | 기각 |
| H2 | T4 당김 0.14 → 0.20m | T4 24 → 49 | 지지, 최종 모델에 포함 |
| H3 | T7 손잡이 잡는 위치 +5.5cm | T7 11 → 27, 미끄러짐 36 → 0 | 지지, 최종 모델에 포함 |
| H4 | T10 캔 잡는 방향 90도 | 오라클 허용 폭 시험에서 기존 방향이 더 넓음 | 시험에서 중단 |
| H5 | T3 시범 50 → 100개 (expert 만 학습) | T3 13 → 13 | 기각 |
| H6 | T2 그릇 무는 깊이 3 → 12mm | 오라클 허용 폭 시험에서 3mm 가 더 넓음 | 시험에서 중단 |
| demo700 | 시범 500 → 700개 (expert 만 학습) | T2 26, T3 12, T10 12 (변화 없음) | 기각 (이 설정에서는) |
| F1 | 손끝 위치 loss 만 (expert 만 학습) | T3 15, T10 10 | 단독으로는 기각 |
| F2 | VLM 까지 학습 | 325 → 354 | 지지 |
| F3 | F2 + 손끝 위치 loss | 354 → 366 (T3 12 → 24, T9 는 21 → 15) | 지지 |
| F4 | F3 + 시범 700개 | 네 task 86 → 107 (T9 15 → 32, T3 는 24 → 15) | 지지 |
| F5 | F3 + 50,000 step | 네 task 86 → 125, 10개 task 417 | 지지 |
| F8 | F3 에서 T9 시범만 더 깊이 미는 시범으로 (+0.4cm) | T9 15 → 32, 덜 닫힘 13 → 4 | 지지 (최종 모델에는 넣지 않음) |
| F9 | F4 + T1·T7 시범 100개 | T1 + T7 78 → 88 | 지지 |
| F6 | F4 + 50,000 step (시범 700개) | T2 41, T3 26, T10 38 (T9 는 27회에서 중단, 21 성공) | 1단계만 |
| F10 | F9 + 50,000 step | 437/500 | 지지 |
| F11 | F10 에서 T9 기본 50개를 더 깊이 미는 시범으로 | T9 47 → 39, 덜 닫힘 2 → 9 | 기각 |
| F12 | F10 에서 100,000 step | 458/500 (T3 25 → 32, T10 36 → 44, T9 47 → 43); 3회 평균 464.7 | 지지 (12-15 까지 최종 모델) |
| **F18** | F12 에서 T3 시범을 옆에서 잡는 시범 50개로 (정우진 데이터) | **472/500** (T3 31.7 → 47, T10 46.0 → 40); 2회 평균 473.0 (94.6% ± 0.3) | **지지 (기준 471), 최종 모델** |
| F16 | F10 에서 시각 인코더 마지막 1층도 학습 (50,000 step) | T3 25 → 29, T10 36 → 44 (합 61 → 73, 기준 67). 나머지 8개는 평가하지 않음 | 1단계 지지 (T10 의 넓게 잡힘 8 → 0). 최종 모델에는 넣지 않음 |
| F15 | F10 에서 손가락 벌림 관측 2칸을 가림 (50,000 step) | T3 25 → 26, T10 36 → 42 (합 61 → 68, 기준 67). 나머지 8개는 평가하지 않음 | 1단계는 넘었으나 겨냥한 '다시 열기'는 줄지 않음 (T3 13 → 27회, T10 8 → 10회). 가설은 지지되지 않음 |
| F17 | F12 에서 시각 인코더 마지막 1층도 학습 (100,000 step) | 7,000 step 에서 중단 (일정) | 판정 없음 |
| F7 | F3 에서 T1·T2·T5 시범 교체 (놓는 위치, 무는 깊이, 문 여는 손가락) | 학습만 하고 평가하지 않음 | 판정 없음 |

모든 판정 기준과 예측은 결과를 보기 전에 `team/notes/predictions_*.md` 에 적었고, 틀린 예측도 그대로 남겼습니다.

남은 약점은 T3 입니다(F12 32/50). 시범 수(50 → 100)와 학습량 25,000 → 50,000 으로는 움직이지 않았고(24~28), 100,000 step 에서 처음 올랐습니다.
F12 의 T3 실패 18회 중 13회가 잡기 단계입니다. 첫 파지 뒤 손가락 벌림으로 따로 세면 병을 못 잡은 채 손을 닫은 회차가 11회입니다(위치 오차).
T10 은 F10 에서 '캔을 넓게 잡은 뒤 다음 재계획에서 손을 다시 여는' 실패가 8회였는데 F12 에서는 1회입니다.
F18 에서 T3 는 47/50 이 되었고 (파지 실패 0회), 이제 남은 약점은 T10 (1회차 40/50, 운반 중 놓침 9회; 2회차 41/50) 입니다.

## 9. `team/` 폴더

`team/scripts/` 는 우리가 실제로 돌린 스크립트의 기록입니다(`~/vla_lab_runs`, `~/datasets/vla_lab*` 폴더 구조를 가정합니다. 사용자 홈 경로만 `$HOME` 으로 바꿨습니다). 재현에 필요한 것은 위 3~6절의 명령과 아래 두 파일입니다.

| 묶음 | 파일 |
|---|---|
| **학습 (재현에 필요)** | `train_screen.py` (학습 래퍼 사본 + 손끝 위치 loss), `fk_table.py` (손끝 위치 Jacobian 표), `diagnose_grasp.py` (fk_table 이 쓰는 기구학 모델) |
| 수집·병합·학습 관리 | `baseline_collect.sh`, `h2_t4pull20.sh`, `h3_t7grasp55.sh`, `exp_collect.sh`, `d800_collect2.sh`, `full_train.sh`, `f9_chain.sh`, `f10_chain.sh` |
| 평가 관리 | `eval_jobs14.sh` (목록 순서대로 최대 2개씩, GPU·RAM 한도와 화면 검증 확인), `queue_insert.py`, `stage_finish.sh`, `stage_table.py`, `render_guard.sh`, `vram_by_condition.py` |
| 실패 진단 | `diagnose_eval.py`, `diagnose_t7.py`, `diagnose_grasp.py`, `grasp_tracking.py`, `diagnose_t3_angle.py`, `t9_push.py`, `demo_margin.py` |
| 오라클 허용 폭 탐침 | `t7_grasp_probe.py`, `t10_grasp_probe.py`, `t2_rim_probe.py`, `h12_gate.py` |
| 모델 안쪽 진단 | `offline_tracking.py`, `probe_features.py`, `loss_share.py` |
| 결과 정리 | `build_results.py`, `make_figures.py` |
