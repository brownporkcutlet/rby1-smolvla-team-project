# F18: 1회차 결과 (공개 seed 100000~100049, task 당 50회)

```
task    success    rate            95% CI
T1      49/50     98.0% [ 89.4,  99.9]
T2      47/50     94.0% [ 83.5,  98.7]
T3      47/50     94.0% [ 83.5,  98.7]
T4      50/50    100.0% [ 92.9, 100.0]
T5      46/50     92.0% [ 80.8,  97.8]
T6      50/50    100.0% [ 92.9, 100.0]
T7      48/50     96.0% [ 86.3,  99.5]
T8      49/50     98.0% [ 89.4,  99.9]
T9      46/50     92.0% [ 80.8,  97.8]
T10     40/50     80.0% [ 66.3,  90.0]
macro average over 10 tasks: 94.4%  (total 472/500)
```

## 실패 분류 (vla_lab/scripts/failure_analysis.py)

| Task | 실패/전체 | 접근 | 파지 | 운반 | 배치·조작 | 시간 초과 |
|---|---|---|---|---|---|---|
| T1 | 1/50 | 0 | 0 | 1 | 0 | 0 |
| T2 | 3/50 | 0 | 2 | 1 | 0 | 0 |
| T3 | 3/50 | 0 | 0 | 3 | 0 | 0 |
| T4 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T5 | 4/50 | 0 | 0 | 0 | 4 | 0 |
| T6 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T7 | 2/50 | 0 | 1 | 1 | 0 | 0 |
| T8 | 1/50 | 0 | 1 | 0 | 0 | 0 |
| T9 | 4/50 | 0 | 0 | 0 | 3 | 1 |
| T10 | 10/50 | 0 | 1 | 9 | 0 | 0 |
| 합계 | 28/500 | 0 | 5 | 15 | 7 | 1 |

## 평가 VRAM (nvidia-smi)

```
eval_f18_r1: peak of one evaluation process 5130 MiB; peak of all GPU processes together 9978 MiB (10 tasks with a per-task log)
  T1: own process 4733 MiB (pid 1630219), all GPU processes 9472 MiB
  T2: own process 4893 MiB (pid 1566442), all GPU processes 9632 MiB
  T3: own process 4970 MiB (pid 1388084), all GPU processes 9961 MiB
  T4: own process 4718 MiB (pid 1846899), all GPU processes 9457 MiB
  T5: own process 4766 MiB (pid 1887813), all GPU processes 9624 MiB
  T6: own process 4999 MiB (pid 1890675), all GPU processes 9626 MiB
  T7: own process 4890 MiB (pid 1697774), all GPU processes 9629 MiB
  T8: own process 4811 MiB (pid 1921513), all GPU processes 9438 MiB
  T9: own process 4987 MiB (pid 1451221), all GPU processes 9978 MiB
  T10: own process 5130 MiB (pid 1389768), all GPU processes 9978 MiB
```

# F18: 2회차 결과와 평균 (공개 seed 100000~100049, task 당 50회)

| task | 1회 | 2회 | 평균 |
|---|---|---|---|
| T1 | 49 | 50 | 49.5 |
| T2 | 47 | 47 | 47.0 |
| T3 | 47 | 48 | 47.5 |
| T4 | 50 | 50 | 50.0 |
| T5 | 46 | 46 | 46.0 |
| T6 | 50 | 50 | 50.0 |
| T7 | 48 | 50 | 49.0 |
| T8 | 49 | 50 | 49.5 |
| T9 | 46 | 42 | 44.0 |
| T10 | 40 | 41 | 40.5 |
| 합계 | 472 | 474 | 473.0 (94.6% ± 0.3) |

## 2회차 실패 분류 (vla_lab/scripts/failure_analysis.py)

| Task | 실패/전체 | 접근 | 파지 | 운반 | 배치·조작 | 시간 초과 |
|---|---|---|---|---|---|---|
| T1 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T2 | 3/50 | 0 | 1 | 2 | 0 | 0 |
| T3 | 2/50 | 0 | 2 | 0 | 0 | 0 |
| T4 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T5 | 4/50 | 0 | 0 | 0 | 4 | 0 |
| T6 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T7 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T8 | 0/50 | 0 | 0 | 0 | 0 | 0 |
| T9 | 8/50 | 0 | 1 | 4 | 3 | 0 |
| T10 | 9/50 | 0 | 3 | 6 | 0 | 0 |
| 합계 | 26/500 | 0 | 7 | 12 | 7 | 0 |
