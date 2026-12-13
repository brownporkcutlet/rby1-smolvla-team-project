# Prediction written before eval_n10_r1 was started (2026-12-03 13:57 KST)

Change: only the inference setting `--n-action-steps 50 -> 10` (same checkpoint smolvla_t1_t10/last, no retraining).
Known when this was written: baseline r1 T10 11/50 (complete), T7 5/23, T9 15/32 (partial). TA baseline for the rest.

Mechanism being tested: with 50, the policy plans 3.3 s at once. In the demonstrations the first grasp
closes at step 43-48 in T1, T2, T3, T9, T10, so approach + close are executed from the first image only.
With 10 the policy looks again at steps 10, 20, 30, 40 before that close.

Predictions (success out of 50; baseline numbers are the TA's unless marked ours):
- First-grasp-in-first-chunk tasks should gain the most:
  T10 11 (ours) -> 16 or more; T3 16 -> 22 or more; T2 25 -> 30 or more; T9 23 -> 27 or more; T1 42 -> 42 or more.
- At the first close, the hand-object horizontal distance of T10 (median 2.6 cm in failures, 1.3 cm in successes
  at n=50) should shrink; the close step itself should stay near 46.
- Later-chunk grasps should change little: T10 second object, T7 bowl, T8 (close at step 65).
- T4: unknown direction. Re-planning at step 130 (drawer mid-pull) could fix the early release, or the more
  frequent re-planning could make the pull hesitate. No prediction; report whichever happens.
- T5, T6: already 90 % and 98 %; expect no change beyond +-3 episodes.

What would count against the mechanism:
- T10/T3/T2/T9 grasp-stage failures do not drop (within +-3 episodes each), or
- the hand-object distance at the first close does not shrink.
Then the first-chunk explanation is rejected and re-planning frequency is not the lever.

Known risk: more frequent re-planning can produce hesitation or oscillation between chunks, which would show up
as more time-outs and more gripper switches per episode (n_close). One evaluation round has a spread of about
+-10 percentage points per task (50 episodes), so single-task changes below ~7 episodes are not conclusive alone.
