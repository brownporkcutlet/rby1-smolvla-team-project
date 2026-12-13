# H6 (T2: how deep the fingers bite the bowl rim, 3 mm -> 12 mm): criteria written before any H6 test or result (2026-12-05 10:05 KST)

Hypothesis (plan document, section 33): the T2 demonstrations bite the rim only 3 mm, so with the policy's error of
a few mm to 1 cm the bowl is missed or slips out during transport. T1 (12 mm) has 7 grasp failures, T2 (3 mm) 20.
Change (one factor): TCP depth below the bowl's top in the T2 demonstrations, 0.003 -> 0.012 m
(oracle.py switch ORACLE_T2_GRASP_DEPTH, default 0.003 = TA oracle). Same 50 seeds as the baseline T2 data.
Training set: the combined set (T4 pull 0.20, T7 grasp +0.055) with T2 replaced, 500 demonstrations; seed 1000,
25,000 steps, batch 16, checkpoints/last; evaluation unchanged. Model: smolvla_combo_t2depth12.

Comparison: the combined model's first evaluation of T2 (eval_combo_r1): 24/50; failures grasp 18, transport 7, place 1.
Criteria (copied as given):
- Supported: grasp + transport failures 25 -> 13 or fewer AND successes 29 or more.
- Partly supported: only the failures reach 13 or fewer.
- Rejected: grasp + transport failures 21 or more.
After T2, T1 is evaluated with the same model (side effect on the other rim grasp).

Gates before any collection:
1. Records (no simulator): in eval_baseline_r1 and eval_combo_r1, T2 and T1, split the bowl grasps into lifted /
   closed but not lifted / lifted and lost during transport; per group the hand height at the close (relative to the
   rim and to the demonstrations), how far the fingers went below the rim, the gripper opening after closing, and
   when / how high the bowl falls. Does the T2 failure look like "bitten too shallow", and how does T1 differ?
2. Oracle tolerance (one simulator): default switch bit-identical; depth 3 mm and 12 mm, grasp point shifted in
   height by +-0.5 and +-1 cm and horizontally across the rim by +-1 and +-2 cm (<= 20 cells): is the bowl lifted
   and held to the end of the carry? Full 12 mm demonstrations on seeds 0, 17, 42: saved, no self-contact, not an
   early verdict, placed where the baseline places it. If 12 mm is ambiguous, 8 mm in the same probe.
Collect only if gate 1 shows "bitten too shallow" AND 12 mm tolerates more in gate 2.

Known when this was written (from logs/grasp_diagnosis.md, baseline model): T2 first grasps lifted 28, missed 22;
median hand error of the missed ones x -0.3 / y -0.4 / z +0.1 cm; the height error is +0.1 cm in both groups, and
a horizontal error below 2.5 cm does not separate them (16 of 28 lifted vs 7 of 16 missed). I had marked the 3 mm
depth as a possible cause that this record could not confirm.

My expectation: gate 1 will show that the missed T2 grasps close at about the demonstrated height with the hand
1-3 cm off horizontally (across or along the rim), i.e. not specifically "too shallow"; but a deeper bite could
still tolerate more horizontal error, which only gate 2 can show. The READY (tilted) hand used in T2 may collide
with the bowl or the box at 12 mm (the T1 comment in oracle.py says the tilted hand drops the palm edge to TCP
height), in which case 12 mm fails gate 2 outright. I put the chance that H6 passes both gates at about one in three.

## Outcome (2026-12-05 10:23 KST): stopped at gate 2, no collection, no training
- Gate 1 (records): partly supportive. T2 loses the bowl when the hand is more than 0.5 cm short of the rim toward the
  robot (held 1 of 28 over the two models; T1: 11 of 25), the gripper then closes on nothing. No direct sign of
  "too shallow": grasps closed above the demonstrated height are not worse (10 of 25 held vs 11 of 23), grasps more
  than 1 cm deeper are (5 of 23).
- Gate 2 (oracle tolerance, seed 0): 3 mm holds in 9 of 9 cells (across the rim +-1, +-2 cm; height +-0.5, +-1 cm);
  12 mm holds in 5 of 9 and fails exactly toward the robot (-1, -2 cm) and lower (-0.5, -1 cm), where the tilted hand
  is stopped 0.6-1.1 cm above its target. The 12 mm demonstrations add a hand-bowl contact (25 frames) and seed 0
  places the bowl 2.4 cm away from the baseline's place.
- So the deeper bite narrows the tolerance instead of widening it. My expectation (one in three to pass both gates;
  the tilted hand may collide at 12 mm) was on the right side. Details: logs/h6_gate1.md, logs/h6_gate2.md.
