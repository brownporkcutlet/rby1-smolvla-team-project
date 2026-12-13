# Prediction written before the H2 data was collected (2026-12-03 19:27 KST)

Change: only the T4 demonstrations. The oracle pulls the drawer handle 0.20 m instead of 0.14 m
(ORACLE_T4_PULL, branch team-exp). Same seeds 0..49, 50 demonstrations, same merge order, same training
settings (seed 1000, 25,000 steps, batch 16), evaluation unchanged (n_action_steps 50, checkpoints/last).

What the baseline shows (our r1, T4 after 26 episodes: 13 success / 13 failure, all failures "place"):
- demonstrations: drawer crosses the 0.1148 m criterion at step 131, the hand lets go at step 139 (8 steps later)
  with the drawer at 0.1349 m; it then springs back 6 mm to 0.1290 m (margin 14 mm).
- policy failures: lets go at step 135 (median) with the drawer at 0.1146 m, spring-back about 9 mm, final 0.1085 m.
- policy successes: final 0.1227 m, i.e. only 8 mm above the criterion.
- the drawer follows the hand in both (0.93-0.96 of the hand travel), so it is not a slipping grasp.
So the release timing of the policy scatters by about +-5 steps (0.3 s) and the demonstrations leave less
margin than that scatter.

Predictions for the H2 model, T4, 50 public seeds:
- success 45/50 or more (baseline: about 50 %); "place" failures 5 or fewer.
- drawer at release about 0.17-0.19 m, final drawer opening above 0.15 m in successes.
- if the release still comes a few steps early, the drawer is already far past the criterion, so it should not matter.
- other tasks: unchanged within the run-to-run spread (about +-5 episodes per task); their data is identical,
  only the action normalisation statistics move slightly because the T4 demonstrations are longer.

What would count against the hypothesis:
- T4 success below 35/50, or
- T4 failures that still end with the drawer below 0.1148 m although the demonstrations end near 0.19 m
  (that would mean the policy stops pulling early for another reason than release timing), or
- a new failure type caused by the longer pull (self contact, arm limits, time-out at the 516-step horizon).
Expected overall effect if supported: about +20 T4 episodes out of 500, i.e. roughly +4 percentage points on the 10-task mean.
