# Linear probe on the frozen features: interpretation written before any result (2026-12-05 04:44 KST)

Question: the model's first predicted grasp follows the bottle's left-right position with slope 0.2 even on training
frames (logs/offline_tracking.md). Is the bottle's position present in the frozen visual features and the action
expert does not use it, or is it absent from what the action expert is given?

Data: first frame of the 100 T3 demonstrations (baseline 50 + extra 50), three cameras. Split by episode, 5-fold
cross-validation; everything reported is on held-out episodes. Targets: bottle x, y (cm), yaw as sin 2θ / cos 2θ.
Features (baseline model, checkpoint last; the visual and language parts are frozen = smolvla_base weights):
 (a) vision encoder output in the form the model uses it (after the connector: 64 tokens per image), per camera and all;
 (b) the value states of the VLM layers that the action expert attends to (the cache handed to the expert);
 (c) baseline without features: the resized input images averaged down to a small pixel grid.
Readout: ridge regression on the mean over tokens and on all tokens; regularisation chosen by inner cross-validation.
The same probe is also run with the MODEL'S PREDICTED grasp position as the target.

Pre-agreed reading (from the plan):
- held-out error <= 1 cm (R2 >= 0.75) for bottle x, y -> the information is there; the action expert does not use it.
- error close to the bottle's own spread (about 2 cm) or R2 < 0.3 -> the information is not in the frozen features.
- in between -> partly there.

Caveats stated now:
- n = 100 with up to ~61,000 feature dimensions (all tokens of one camera): a linear probe can fail for lack of data
  even when the information is present. A low R2 on all tokens together with a high R2 on a compact summary (or the
  reverse) is reported as such, and the pixel baseline (c) tells how hard the readout is without any encoder.
- A probe that reads the position from raw pixels but not from the features would show that the encoder discards it;
  a probe that reads it from the features at (a) but not at (b) would put the loss inside the frozen VLM layers.
- Linear readability is a lower bound on the information, not a measure of what a trained action expert could use.

My expectation: the bottle moves by 8 cm, which I expect to be about 30-60 pixels in the 512-pixel front image and
well under one token (64 px) per 2 cm; so the mean over tokens will read y poorly (R2 < 0.3) and all tokens of the
front camera will read it partly (R2 0.3-0.75, error 1-1.5 cm). I expect x (depth) to be read no better than y from
the front camera, and the wrist cameras to add little at the READY pose. For the layers handed to the expert (b)
I expect about the same as (a). If that holds, the verdict would be "partly there"; whether the action expert's
output (slope 0.2 in y, 0.7 in x) uses less than the features allow is then read from the two probes side by side.
