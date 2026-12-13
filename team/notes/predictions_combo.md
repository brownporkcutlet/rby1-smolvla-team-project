# Combined model (H2 + H3): prediction written before it was trained (2026-12-04 13:55 KST)

Change: the training set uses the H2 demonstrations for T4 (pull 0.20 m) AND the H3 demonstrations for T7
(handle grasp DY +0.055 m, pull 0.200 m, joint-space return); the other eight tasks are the baseline demonstrations.
500 demonstrations, baseline merge order, seed 1000, 25,000 steps, batch 16; evaluation unchanged
(n_action_steps 50, checkpoints/last). No new collection.

Known when this was written (one evaluation each, 50 public seeds):
- baseline model: T4 24/50, T7 11/50, 280/500 in total;
- H2 model: T4 49/50 (other tasks still being evaluated);
- H3 model: T7 27/50 (other tasks still being evaluated).

Prediction: the two changes only alter the demonstrations of different tasks, so their effects add.
- T4 within +-5 episodes of the H2 model (49), i.e. 44 or more;
- T7 within +-5 episodes of the H3 model (27), i.e. 22 to 32;
- each of the other eight tasks within +-5 episodes of the baseline model
  (T1 42, T2 23, T3 13, T5 43, T6 49, T8 40, T9 24, T10 11).
If these hold the total would be about 280 + 25 + 16 = about 320/500 (64 %).

Anything outside these ranges is reported as an interaction between the two changes (or as run-to-run spread,
once the repeated baseline evaluation gives its size).
