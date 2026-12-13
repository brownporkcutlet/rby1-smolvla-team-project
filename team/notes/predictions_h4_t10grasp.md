# H4 (T10 grasp direction turned 90 deg): criteria written before any H4 test or result (2026-12-04 14:05 KST)

Change (one factor): in the T10 demonstrations both cans are grasped with the fingers closing along y (left-right)
instead of x (front-back). oracle.py switch ORACLE_T10_GRASP_AXIS=y; the default (x) is the TA oracle.
Everything else as the baseline: same 50 seeds (0..49), 500 demonstrations, same merge order, seed 1000,
25,000 steps, batch 16, checkpoints/last, evaluation unchanged.

Baseline (eval_baseline_r1, one evaluation, 50 public seeds): T10 11/50; failures 39 = grasp stage 32, transport 7.

## Criteria (from the plan document, section 19; copied as given)
- Supported: T10 grasp-stage failures 32 -> 16 or fewer AND successes 11 -> 16 or more.
- Partly supported: only the grasp-stage failures reach 16 or fewer.
- Rejected: grasp-stage failures 26 or more.
- Mechanism numbers to report: share of grasps with a left-right error of 2.5-5 cm that lift the can;
  the new model's hand-error standard deviation in x and y.

## Gates before any collection
- Test 1 (feasibility): full demonstrations with the new direction on seeds 0, 17, 42: SAVED, no self-contact,
  not an early verdict, both cans put into the basket. If the later arm postures differ (as in T7), one attempt
  to repair it the same way (return to the reference joint posture), no more.
- Test 2 (tolerance map): oracle grasp point shifted by +-1.5 and +-3 cm in x and in y, old and new direction,
  grasp phase only (<= 20 cells): is the can lifted by 3 cm or more?
- Collect only if test 1 passes AND the new direction is wider against the policy's error distribution
  (its y tolerance wider than the old direction's, its x tolerance about twice the policy's x error sd of 1.3-1.5 cm).
  Otherwise no collection; report the map and the reason.

## What was known when this was written
- Baseline policy at the grasp (episodes where the can was not pushed before the close; grasp_tracking.txt):
  soup can hand-error sd x 1.5 / y 2.3 cm, tomato sauce x 1.3 / y 1.9 cm; a horizontal error below 2.5 cm
  separates lifted from missed (soup 16 of 19 lifted vs 2 of 18 missed; tomato 24 of 26 vs 2 of 10).
- The tracking slopes in y are NOT well determined: soup -0.82 [95% bootstrap -3.08, +0.38] by least squares,
  +0.15 Theil-Sen, +0.20 without two episodes whose hand is more than 8 cm away; tomato +0.10 [-0.80, +0.48],
  +0.28, +0.37. (The table in grasp_diagnosis.md gave the trimmed values 0.20 / 0.37 for T10 next to untrimmed
  values for the other tasks; that mix was my mistake.) The error sd, not the slope, is the firm number.
- Demonstrations: finger clearance per side about 1.5 cm for the soup can (from the gripper opening).

## My expectation before test 2 (so that the map cannot be read to fit afterwards)
A top-down pinch has two different limits. Along the closing direction the limit is the finger clearance:
an error beyond about 1.5 cm puts a finger on top of the can while the hand descends. Across the closing
direction the limit is how far off-centre flat fingers can still squeeze a cylinder without pushing it out
(about the half-width of the finger pads, not recorded). So turning the hand does not automatically widen
the tolerance in y: it replaces "pad half-width" by "clearance about 1.5 cm". I expect the old direction to
fail at x +-3 cm and probably hold at y +-1.5 cm; whether the new direction holds at y +-3 cm is the open
question, and I put it at less than even odds. If the new direction's y tolerance is not wider than the old
one's, H4 stops here without collection.

## Outcome (2026-12-04 18:25 KST): stopped at the gate, no collection, no training
- Test 1 passed (seeds 0, 17, 42 saved, no self-contact, full move sequence, both cans in the basket).
- Test 2 did not pass. +-1.5 cm: lifted in every cell in both directions. +-2.25 cm: old direction 7 of 8, new direction
  4 of 8 (old direction across its closing axis, i.e. shifted in y: 4 of 4 without pushing the can). +-3 cm: old 1 of 8,
  new 2 of 8. Depth variants (5 cm, 1.5 cm) do not widen anything.
- My expectation was half right: the closing direction is limited by the finger clearance, as expected; I had put
  the new direction's chance of holding at y +-3 cm "below even odds" (it held in 2 of 4). What I did not expect is that
  the old direction tolerates a 2.25 cm shift ACROSS its closing axis completely, which makes it the better match to a
  policy whose larger error is in y.
- Details: logs/t10_grasp_tolerance.md, logs/h4/far_misses.txt, logs/h4/policy_error_boxes.txt.
