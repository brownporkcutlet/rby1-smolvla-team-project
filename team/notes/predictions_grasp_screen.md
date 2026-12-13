# Grasp screening (short continued training + offline tracking): design, criteria and predictions
Written 2026-12-06 04:55 KST, before any of these runs. Not to be edited after results; outcomes are appended below.

Why: the final model (H2+H3) leaves T2, T3, T9, T10 at the baseline level; 118 of its 175 failures are grasp failures.
The diagnostics say the model's first predicted grasp follows the object's left-right position with slope 0.2 although
the position is in its input features. Goal: find, in 40-minute units, a change that makes the hand follow the object
on UNSEEN layouts, before spending a 5-hour training and a simulator evaluation on it. Diagnostic models, never a submission.

## Common conditions
Start: ~/vla_lab_runs/smolvla_t4pull20_t7grasp55/checkpoints/last (the final model). Data: the merge it was trained on
(RBY1-T1-T10-T4pull20-T7grasp55, 500 demonstrations, 10 tasks), so the normalisation statistics are the model's own
(check: loss at step 100 in the 0.01 range). 3,000 steps, batch 16, seed 1000, learning-rate schedule as in
diag_t3_continue_basenorm (warm-up 120 steps to 1e-4, cosine to 2.5e-6 at 3,000).
- S0 control: nothing changed (the effect of continuing itself).
- S1 grasp-window loss weight: per-step loss x5 for target actions whose frame lies from 30 frames before to 5 frames
  after a gripper-close command starts (either hand), x1 elsewhere; not re-normalised, so the mean loss scale rises by
  the share of weighted frames. Implemented outside lerobot (training wrapper with a switch; off = original code path).
- S2 VLM unfrozen: train_expert_only=false (vision encoder still frozen). VRAM cap lifted in a copy of the wrapper;
  peak by nvidia-smi recorded; the training process alone must stay within 16 GB; if not, stop and report (no smaller batch).
- S3 more demonstrations: only after S0-S2 are reported.

## Measurement (unseen layouts only, first predicted chunk, method of offline_tracking.md)
- T3: the existing T3_extra50 demonstrations (seeds 55-112, 50 saved; never used for training in S0-S3).
- T10: 50 new baseline-oracle demonstrations collected for measurement only, first can (alphabet_soup). The baseline T10
  data used seeds 0-50, so the measurement set starts at seed 51 (not 50).
Reported per model: tracking slope x and y with 95% bootstrap interval, hand-yaw slope (T3), and the number of
layouts whose predicted grasp is within 2.5 cm horizontally of the object ("within 2.5 cm", of 50). Also for the
starting checkpoint (final model, 25K).

## Verdict rule (fixed now)
A variant PASSES if T3-unseen "within 2.5 cm" is at least 8 higher than S0 AND T10-unseen "within 2.5 cm" is not lower
than S0. Only the best passing variant becomes a candidate for a full training. If none passes: no full training, table only.

## My predictions
Reference points I already have (baseline model, same method): T3 unseen within 2.5 cm 23/50, slope y 0.12, x 0.51;
after 3,000 more steps on T3 alone (clean run) 26/50, slope y 0.22.
- Starting checkpoint (final model 25K): T3 unseen 20-26 of 50, slope y 0.05-0.20; T10 unseen 24-32 of 50.
- S0: T3 unseen 21-27 (within +-3 of the start), slope y 0.10-0.20; T10 unseen within +-4 of the start. Loss at step 100 about 0.008-0.012.
- S1: T3 unseen S0 +2 to +5, slope y 0.15-0.30; T10 unseen S0 -2 to +4. I expect it NOT to pass (+8 needed): concentrating
  the whole training on T3 gave only +3. Chance of passing: about 15%.
- S2: T3 unseen S0 -2 to +6, slope y 0.10-0.35; training process VRAM 10-14 GB (fits in 16 GB); step time 1.5-2x S0.
  Chance of passing: about 25%. It is the only variant that changes what the action expert is given, so it has the widest spread.
- Chance that at least one of S1, S2 passes: about 30%.

## Outcome (appended 2026-12-06 09:02 KST; the text above is unchanged)
Runs: S1 switch check 05:25 (off = bit-identical loss, on = manual weighting to 1.9e-7). S0 05:25-05:55 (29 min, loss at step 100 0.010,
training process 6,554 MiB); S1 05:55-06:23 (28 min, weighted loss 0.016 at step 100, 6,554 MiB); S2 07:42-08:05 alone on the GPU
(23 min, loss 0.011 at step 100, training process 8,506 MiB, 316M trainable parameters instead of 100M). T10 measurement set:
seeds 51-101, 51 attempts, 50 saved (seed 92 failed), collected 04:56-06:39 (104 min, next to a training and an evaluation).

Unseen layouts, first predicted chunk, checkpoint 3K ("within 2.5 cm" of 50; slope [95% bootstrap]):
| model | T3 within 2.5 cm | T3 slope x | T3 slope y | T3 hand yaw | T10 within 2.5 cm | T10 slope x | T10 slope y |
|---|---|---|---|---|---|---|---|
| start (final model 25K) | 31 | +0.49 [+0.37, +0.59] | +0.22 [+0.12, +0.32] | +0.06 | 28 | +0.10 [-0.32, +0.39] | +0.12 [+0.02, +0.22] |
| S0 control | 31 | +0.52 [+0.41, +0.64] | +0.25 [+0.13, +0.36] | +0.05 | 27 | +0.01 [-0.49, +0.43] | +0.15 [+0.07, +0.23] |
| S1 grasp-window loss x5 | 33 | +0.56 [+0.45, +0.67] | +0.21 [+0.06, +0.33] | +0.04 | 29 | +0.11 [-0.30, +0.48] | +0.14 [+0.06, +0.22] |
| S2 VLM unfrozen | 28 | +0.55 [+0.42, +0.68] | +0.14 [-0.00, +0.29] | +0.04 | 29 | +0.23 [-0.20, +0.55] | +0.16 [+0.06, +0.26] |

Verdict by the fixed rule: S1 is +2 over S0 on T3 (needs +8), S2 is -3. NO variant passes. No full training.
Against my predictions: start T3 31 (I said 20-26: too low; the final model's first prediction is closer on these layouts than the
baseline model's 23), T10 28 (24-32: inside). S0 31 = start (within +-3: right). S1 +2 (I said +2 to +5, no pass: right).
S2 -3 (I said -2 to +6: just outside, on the low side), VRAM 8.5 GB (I said 10-14: lower). "At least one passes" (30%): did not happen.

A limit of this screening that the numbers themselves show: the offline count for T3 is 31/50 for the final model and 23/50 for the
baseline model, but in the closed-loop evaluations the hand is within 2.5 cm at the close in 16/50 (final model, both rounds) and
20/50 (baseline, both rounds), and the bottle is pushed more than 1 cm before the close in 14-17 of 50 episodes. So a better first
prediction on demonstration start frames did not carry over to the closed loop here; the offline count is not a validated stand-in
for grasp success. A pass would have needed a closed-loop check anyway; the non-passes show no sign of an improvement to check.
