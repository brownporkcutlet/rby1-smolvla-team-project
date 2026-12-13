# Why does the action expert not use the position that is in its input? Interpretation written before any result (2026-12-05 04:57 KST)

Known so far: the model's first predicted grasp follows the bottle's left-right position with slope 0.2 even on
training frames (offline_tracking.md), while the frozen features it is given contain that position to 0.7 cm
(probe.md). Two diagnostics.

## 1. Loss share (CPU only)
In the normalised action space used for training (mean/std of the baseline merge), a hypothetical predictor that
outputs only the task's mean trajectory (per-step mean of the 50 demonstrations of that task; aligned by step index,
by the first gripper close, and by progress) leaves a mean squared error E_mean. The part of that error that the
object's position and yaw explain (linear, cross-validated by demonstration) is E_pos. Reported for all ten tasks,
T3, T10, and the approach-to-grasp window (the 50 steps before the first close), and per joint: how many normalised
sd a 2 cm left-right shift of the object is.
Relation to the training loss 0.007: the loss is the flow-matching velocity error averaged over 50 steps x 32
dimensions, of which 16 are zero padding, so per real action dimension it is about 0.014; a model whose velocity
field points at a wrong end point a' has loss >= |a - a'|^2 (the factor from the noise level is >= 1), so 0.014 is
an upper bound on the end-point mean squared error per dimension in normalised units.
Pre-agreed reading: if E_mean is of the same order as the loss and E_pos is only a fraction of it, the loss hardly
sees the position: a model can reach loss 0.007 while ignoring it.
My expectation: E_mean (step-index alignment) about 0.02-0.1 because of timing differences, much smaller when
aligned at the close; E_pos about 0.0002-0.001, i.e. a few per cent of the per-dimension loss 0.014; a 2 cm shift is
about 0.05-0.1 sd on two or three arm joints and nothing elsewhere.

## 2. Short continued training (diagnostic model, never a submission)
Start: the baseline model's checkpoints/last. Data: the 50 baseline T3 demonstrations only. 3,000 steps, batch 16,
seed 1000; checkpoints at 1K, 2K, 3K; output ~/vla_lab_runs/diag_t3_continue. No simulator evaluation; the offline
table of offline_tracking.md at each checkpoint for the training set (T3 baseline 50) and the unseen set (T3_extra50).
Pre-agreed reading: training-set left-right slope >= 0.7 -> the expert can learn it; what was missing is training
signal / amount. Below 0.4 -> structural limit. The unseen-set slope says whether 50 demonstrations generalise.
My expectation: training-set y slope rises from 0.21 to about 0.4-0.6 by 3K (the H5 model, which saw T3 twice as
often, reached 0.33 on this set), i.e. probably the undecided band; unseen-set y slope stays below 0.3.
A caveat known now: continuing on T3 alone also changes the task mix (the model may forget the other nine tasks);
that is irrelevant for this question but means the result is about "can the expert fit position on T3", not about a
usable model.

## Outcome (2026-12-06 04:50 KST)
1. Loss share: the loss does see the layout as a whole (ignoring it entirely costs about 0.0137 per dimension, as much as
   the whole per-dimension loss), so the pre-agreed reading "the loss hardly sees the position" does NOT hold in general;
   my expectation (a few per cent) was wrong. But it is insensitive to the left-right coordinate: 2 cm in y is 0.0010-0.0012
   per dimension (7-8% of 0.014), 2 cm in x about five times that. Details: loss_share.md.
2. Continued training: the first run was not clean (normalisation recomputed from T3 alone, loss 26.8 at step 100); it gave a
   training-set y slope of 0.69-0.74. The clean rerun with the baseline normalisation (loss 0.012 at step 100) gives
   0.49 [0.38, 0.59] at 3K: neither ">= 0.7" nor "< 0.4", the undecided band I had expected (0.4-0.6). Unseen set 0.22
   [0.08, 0.35] (expected below 0.3). Details: diag_t3_continue.md.
