# H3 (T7 handle grasp position): criteria written before any H3 result (2026-12-03 20:28 KST)

Diagnosis it rests on (baseline r1, T7, 50 episodes): the first pull holds in 14 episodes and slips in 36
(the bar leaves the fingers when the drawer is about 3 cm open). Grasps whose hand is >= +2.2 cm to the left of the
handle centre at the close step all hold (14/14); all others slip (36/36). The demonstrations grasp at +0.4 cm.

Planned change (one factor): the position at which the T7 demonstrations grasp the drawer handle
(ORACLE_T7_GRASP_DY / ORACLE_T7_GRASP_DZ, branch team-exp). Everything else as in the baseline.
The value is chosen from an oracle tolerance map (seed 0, offsets scanned) before any policy is trained.

Decision rule (same as section 13 of the plan document):
- supported: T7 first-pull slips 36 -> 18 or fewer out of 50, AND the T7 success rate rises by at least
  2x the standard deviation of the repeated baseline evaluations;
- partly supported: slips drop to 18 or fewer but the success rate does not rise that much;
- rejected: 30 or more first pulls still slip.
Measured with diagnose_t7.py on 50 public seeds (n_action_steps 50, checkpoints/last).

Not yet known when this was written: whether any grasp position tolerates a +-2-3 cm error (the tolerance map),
and why +2.2 cm is the boundary (contact geometry is not recorded).

---

## Revision, 2026-12-03 20:50 KST (after the oracle tolerance map, before any H3 collection, training or evaluation)

The text above is kept as first written. What changed:
- The idea "the demonstrated grasp only holds in a narrow range" was NOT supported by the tolerance map
  (logs/t7_grasp_tolerance.md): the oracle held in all 12 offsets tested.
- Revised hypothesis: in the existing T7 demonstrations the hand is blocked before it reaches its commanded
  grasp point (commanded vs actual differ by 0.6-1.7 cm) and closes about 1 cm above the handle; the policy does
  not reproduce that contact state and its grasp slips. In the unobstructed zone (commanded y +3.0 to +6.5 cm
  from the handle centre) commanded and actual positions agree. Moving the demonstrated grasp to the middle of
  that zone (ORACLE_T7_GRASP_DY=+0.055, DZ=0) should reduce the slips.
- Decision rule: unchanged (supported: first-pull slips 36 -> 18 or fewer AND T7 success up by >= 2x the SD of
  repeated baseline evaluations; partly supported: slips only; rejected: 30 or more still slip).
- Additional number to check: the height error z of the policy's hand at the grasp (baseline: slipping
  episodes median +1.1 cm, holding episodes 0.0 cm) should come down to about 0.
- Expectation to keep in mind: even with the drawer open, the bowl phase still fails sometimes
  (baseline: 8 successes out of the 14 episodes whose first pull held).

## Addition, 2026-12-03 21:30 KST (before H3 collection, training or evaluation)

A joint-space return move was added to the H3 demonstrations (ORACLE_T7_POST_DRAWER_RESET=1, commit on team-exp).
Reason: with the shifted handle grasp alone the oracle could not finish the task. The hand ends the drawer phase
5.5 cm further left, the differential IK then continues in another elbow posture (left_arm_0 differs by 1.08 rad
above the bowl at the same TCP position), the bowl approach misses by 3.5-5.4 cm and the arm touches the torso.
Shortening the pull so the drawer ends at the baseline opening did not help (tested, failed the same way).
The return move goes, after the hand has left the handle and risen to z = 1.15 m, to the joint targets the TA oracle
has at that point (identical for all baseline seeds). With it, seeds 0, 1, 17 and 42 are SAVED without self contact,
610-619 frames (baseline 615-625), bowl approach error 0.5 cm, and the arm posture at the bowl grasp is within
0.005 rad of the baseline (seed 0).
Consequences to keep in mind when reading the result:
- the H3 demonstrations differ from the baseline in the grasp position AND contain this short return move
  (about 1 s); the drawer ends 0.222 m open instead of 0.193 m because the hand no longer loses 2.5 cm of the pull;
- the handle is grasped at step 57 instead of 80, so the T7 timeline is 23 steps earlier until the bowl phase.
The decision rule above is unchanged.

## Addition, 2026-12-03 21:40 KST (before H3 collection, training or evaluation)

The commanded pull of the H3 demonstrations was changed from 0.225 m to 0.200 m (ORACLE_T7_PULL=0.200).
Reason: with the new grasp the drawer follows the hand fully, so the TA's 0.225 m command left the drawer 0.222 m open
instead of the baseline's 0.193 m. With 0.200 m the drawer is 0.201 m open at release and 0.190-0.191 m at the end
(baseline 0.200 / 0.192-0.193), so the drawer opening and the bowl placement match the baseline and the intended
difference is narrowed to the handle grasp position (plus the short joint-space return move described above).
Checked on seeds 0 and 17: SAVED, no self contact, 602 / 600 frames (baseline 616 / 615), bowl approach error 0.4-0.5 cm,
drawer unchanged during the return move, joint targets from lifting the bowl to releasing it within 0.04 / 0.06 rad of
the baseline (0.125 rad with the 0.225 m pull). The single demonstration already collected with 0.225 m (seed 0) is kept
aside in ~/datasets/vla_lab_exp/T7_grasp55_pull225_partial and is not used. The decision rule is unchanged.
