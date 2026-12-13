# Offline tracking diagnosis: interpretation written before any result (2026-12-05 04:33 KST)

Question: in evaluation the hand does not follow the object's position (T3: slope of hand y on bottle y about 0,
hand-error sd 3-4 cm; wrist yaw slope 0.06). Is that already in the model's FIRST predicted action chunk (a), or is
the prediction right and the error appears during execution (b)?

Method (no simulator, no change to weights or evaluation code): the first frame of each demonstration (three camera
images decoded from the converted dataset, 16-D state, instruction) goes through the same pre-processor as in
eval_smolvla.py; the model predicts one 50-step action chunk (5 fixed noise samples); the joint targets at the first
predicted left-gripper close (if none in the chunk: at the demonstration's close step, capped at the last chunk step)
are turned into a hand position and hand yaw by forward kinematics, and regressed on the bottle's initial position
and yaw. The demonstration's own actions go through the same decoding first: they must give 0 cm and slope 1.
Sets: T3 baseline demonstrations (50, in-sample for the baseline model), T3_extra50 (50, held-out for the baseline
model, in-sample for the H5 model). Checkpoints of the baseline model: 5K, 10K, 15K, 20K, 25K (= last); H5 model: last.

Pre-agreed reading (from the plan):
- both sets near slope 1 -> the first prediction is right; the problem is in execution (closed loop).
- in-sample high, held-out low -> generalisation problem (the model memorises the training layouts).
- both low -> the model does not put the object's position into its actions; if the checkpoint trend still rises
  it is training amount, if it is flat it is a structural limit.

Known limits, stated now so they are not used as excuses later:
- The chunk is 50 steps and about 40% of the T3 demonstrations close the gripper after step 50 (wrist turned far).
  For those the decoded pose is the pose at the last chunk step, which is not yet the grasp. I report "all" and the
  subset whose demonstration closes before step 50 separately, and the validation on the demonstrations' own actions
  shows how much this costs.
- The first frame of a demonstration is exactly what the model saw in training (same video frames), which is the
  most favourable case; evaluation images differ by render noise only.
- "Low" and "high" need a number: I call a slope >= 0.8 with a 95% interval excluding 0.5 "near 1", and a slope
  <= 0.5 with an interval excluding 0.8 "low"; anything between is reported as undecided.

My expectation: SmolVLA is trained to reproduce these exact chunks (final loss 0.007), so I expect in-sample slopes
near 1 for x and y at 25K. For held-out I expect clearly lower slopes in y than in x (y about 0.2-0.6), i.e. the
"generalisation" reading, with the 5K -> 25K trend rising in-sample and roughly flat held-out. For yaw I expect
in-sample slope high and held-out low. If instead in-sample is already low at 25K, the closed-loop numbers are simply
the model's first prediction and execution adds little.
