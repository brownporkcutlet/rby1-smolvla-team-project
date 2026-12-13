# H5 (T3 demonstrations 50 -> 100): criteria written before collection (2026-12-04 14:05 KST)

Change (one factor): the number of T3 demonstrations, 50 -> 100. The 50 new ones are oracle demonstrations of the
unchanged oracle on new layout seeds (training seeds only, below 10000). Training set: the baseline merge plus the
50 new T3 demonstrations = 550 demonstrations (T3 100, every other task 50, limit 100 per task / 1,000 in total).
Seed 1000, 25,000 steps, batch 16, checkpoints/last, evaluation unchanged. Note the training steps stay at 25,000,
so each demonstration of the other tasks is seen about 9% less often (188,315 -> about 205,000 frames).

Baseline (eval_baseline_r1): T3 13/50; failures 37 = approach 4, grasp stage 27, transport 6.

## Criteria (from the plan document, section 19; copied as given)
- Supported: T3 left-right tracking slope -0.07 -> 0.4 or more AND left-right hand-error sd 3.8 -> 2.5 cm or less
  AND grasp-stage failures 27 -> 18 or fewer.
- Partly supported: only the slope reaches 0.4 or more.
- Rejected: slope below 0.2.
Slope and sd are computed exactly as for the baseline: first grasp of the ketchup, episodes where the bottle was
not pushed more than 1 cm before the close, hand y at the close regressed on the bottle's initial y
(scripts/grasp_tracking.py, least squares, no trimming).

## Checked without the simulator before collection (logs/h5_t3_positions.txt, scripts/h5_t3_positions.py)
The layout of a seed is drawn by layout_randomization.sample(default_rng(seed)); recomputed layouts equal the
recorded ones of the 50 saved demonstrations (difference 0) and the evaluation traces (0.00 cm).
- Randomization range of the ketchup: x 0.46..0.54, y 0.28..0.36 (8 cm x 8 cm), yaw -180..180 deg.
- Demonstrations (50 saved): x 0.460..0.536 (sd 2.27 cm), y 0.280..0.359 (sd 1.97 cm).
- Evaluation (seeds 100000..100049): x 0.462..0.539 (sd 2.48 cm), y 0.280..0.355 (sd 2.06 cm).
- Evaluation layouts outside the demonstrations' x-y bounding box: 4 of 50, all by 2-3 mm in x
  (seeds 100008, 100010, 100043, 100046). The evaluation does NOT leave the demonstrated range.
- Nearest demonstration to an evaluation layout (x-y): median 0.51 cm, 90% 0.92 cm, max 1.64 cm.
  Lifted grasps: median 0.46 cm; missed grasps: 0.60 cm (no clear difference).
- Bottle yaw matters to the oracle (the hand turns to the bottle's narrow side). Evaluation layouts with a
  demonstration within 1.5 cm AND 15 deg of yaw (mod 180): 27 of 50; with 56 more seeds (55..110): 42 of 50.
- Baseline collection: 55 attempts for 50 saved, seeds 0..54; 5 oracle failures, all stage "hold"
  (seeds 9, 26, 38, 43, 46). So seeds 50..54 are already in the baseline data: the new demonstrations start at
  seed 55, not 50 (otherwise 5 duplicates).
- Baseline policy by bottle yaw (mod 180): yaw 0..+30 deg 0 of 7 lifted (hand error y median -5.1 cm),
  +30..+60 4 of 9, others 15 of 34. Three of the five oracle failures are also at yaw +7..+37.

## Measurement uncertainty of the criteria (known before the result)
- The baseline slope -0.07 has a 95% bootstrap interval of [-0.44, +0.33] (n = 41 episodes, object y sd 2.1 cm);
  Theil-Sen -0.13. A new model's slope will have a similar interval (about +-0.4). So "slope below 0.2" can
  happen by chance to a model whose true slope is 0.4, and the reverse. The sd criterion (3.8 -> 2.5 cm; 3.1 cm
  without three episodes whose hand is more than 8 cm away) and the grasp-failure count are the firmer numbers.
  I will report the slope with its interval and say so if the verdict rests on the slope alone.
- The hand-error sd in y (3.1-3.8 cm) is larger than the sd of the bottle's y position itself (2.1 cm): the
  policy is not simply going to the mean position; it adds scatter of its own, partly tied to the bottle yaw.

## My expectation
The evaluation is inside the demonstrated x-y range and already has a demonstration within about 0.5 cm, so the
missing ingredient is not x-y coverage. If more demonstrations help, it would be through the yaw dimension
(27 -> 42 of 50 evaluation layouts with a close demonstration in position and yaw). I expect a modest gain:
grasp-stage failures 27 -> about 20-24, slope estimate anywhere in 0.0..0.5, sd about 3 cm; i.e. "not supported
by the three-part criterion" is the most likely verdict, with a real but small improvement in successes
(13 -> 15-20). T1/T2/T4-T10 within +-5 of the baseline is NOT checked in this experiment (only T3 is evaluated).

## Amendment 2026-12-04 14:12 KST — before collection and before training (criteria revised in the plan document, section 19 end, marked 14:40 there)
The first criteria above stay as written. Revised criteria (the slope is reported for reference only, because its
sampling error is too large to decide anything):
- Supported: T3 left-right hand-error sd 3.8 -> 2.5 cm or less AND grasp-stage failures 27 -> 18 or fewer.
- Partly supported: only one of the two.
- Rejected: grasp-stage failures 24 or more AND sd 3.3 cm or more.
(sd as for the baseline 3.8 cm: first grasp of the ketchup, episodes where the bottle was not pushed more than 1 cm
before the close, no trimming; the trimmed value, baseline 3.1 cm, is reported next to it.)
Hypothesis wording, revised: not "the position range is not covered" (it is) but "50 demonstrations do not cover the
COMBINATIONS of position and bottle yaw".
New demonstrations start at seed 55 (confirmed).

Baseline model by bottle yaw (mod 180 deg, 30-deg bins), to be set next to the new model's table after its evaluation
(eval_baseline_r1 T3, first grasp of the ketchup, all 50 episodes; from logs/h5_t3_positions.txt):

| yaw bin (deg) | episodes | lifted | hand error y median (cm) | horizontal error median (cm) |
|---|---|---|---|---|
| -90..-60 | 8 | 3 | -1.5 | 3.7 |
| -60..-30 | 6 | 3 | -0.0 | 1.7 |
| -30..0 | 7 | 2 | -1.8 | 3.9 |
| 0..+30 | 7 | 0 | -5.1 | 5.2 |
| +30..+60 | 9 | 4 | -2.5 | 5.1 |
| +60..+90 | 13 | 7 | -1.0 | 2.2 |
| all | 50 | 19 | | |

Demonstrations per yaw bin (same bins): baseline 50 = [12, 8, 4, 10, 10, 6]; evaluation layouts = [8, 6, 7, 7, 9, 13].

## Outcome (2026-12-05 04:23 KST): REJECTED by the revised criterion

eval_t3x100_r1 T3 (50 public seeds, one evaluation, 23:22-00:59). Training: 550 demonstrations, 25,000 steps, 252 min, loss 0.007, training process 6,752 MiB; evaluation process 5,057 MiB.

| 측정 (T3, 50회) | baseline 모델 | H5 모델 (eval_t3x100_r1) |
|---|---|---|
| 성공 | 13/50 | 13/50 |
| 실패 단계: approach | 4 | 7 |
| 실패 단계: grasp | 27 | 27 |
| 실패 단계: transport | 6 | 3 |
| 실패 단계: place | 0 | 0 |
| 실패 단계: timeout | 0 | 0 |
| 첫 파지로 병이 3cm 이상 들림 | 19/50 | 16/50 |
| 좌우 손 오차 표준편차 (밀리지 않은 episode, 빼지 않음) | 3.8cm (n=41) | 4.1cm (n=34) |
| 같은 값, 손이 8cm 넘게 떨어진 것 제외 | 3.1cm (n=38) | 2.7cm (n=28) |
| 앞뒤 손 오차 표준편차 | 1.7cm | 2.3cm |
| 수평 오차 중앙값 / 2.5cm 미만 횟수 | 3.3cm / 20 | 3.5cm / 20 |
| 좌우 추종 기울기 [95% 구간] (참고) | -0.07 [-0.43, +0.34] | +0.07 [-0.49, +0.64] |

| 병 각도 구간 (180도 주기) | baseline: 횟수 / 들림 / 좌우 오차 중앙값 / 수평 오차 중앙값 | H5 모델: 횟수 / 들림 / 좌우 오차 / 수평 오차 |
|---|---|---|
| -90..-60 | 8 / 3 / -1.5 / 3.7cm | 8 / 3 / -0.3 / 4.1cm |
| -60..-30 | 6 / 3 / -0.0 / 1.7cm | 6 / 2 / +0.4 / 4.5cm |
| -30..+0 | 7 / 2 / -1.8 / 3.9cm | 7 / 2 / -2.6 / 3.6cm |
| +0..+30 | 7 / 0 / -5.1 / 5.2cm | 7 / 0 / -4.5 / 4.8cm |
| +30..+60 | 9 / 4 / -2.5 / 5.1cm | 9 / 2 / -0.8 / 3.5cm |
| +60..+90 | 13 / 7 / -1.0 / 2.2cm | 13 / 7 / -0.1 / 2.1cm |

Verdict: grasp-stage failures 27 (>= 24) and left-right hand-error sd 4.1 cm (>= 3.3 cm) -> rejected. Successes 13 -> 13.
By the first criteria (slope): slope +0.07 [-0.49, +0.64], below 0.2 -> also rejected, with the interval too wide to mean much.
Against my expectation: I expected a small gain (grasp failures 20-24, successes 15-20); there was none.
What stands out: the yaw bin 0..+30 deg is 0 of 7 in BOTH models with the hand about 5 cm to the right of the bottle
(same seven layouts, two independently trained models), while the bin +60..+90 is 7 of 13 in both. Doubling the
demonstrations (0..+30 bin: 10 -> 21 demonstrations; all bins from -90: [12, 8, 4, 10, 10, 6] -> [22, 13, 5, 21, 15, 24]) changed nothing there, so the T3 failure is not a coverage gap
that more demonstrations of the same kind fill.
The oracle's own failures sit in the same yaw region: of its 13 'hold' failures in 113 attempts (seeds 0..112), 9 have a bottle yaw (mod 180) between -30 and +45 deg.
