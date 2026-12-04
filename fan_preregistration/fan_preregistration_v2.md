# Pre-registration, version 2: fan-rig validation of M3L1

Date: 2026-12-04. Committed before the version-2 source models are trained and before any version-2 target result exists.

Version 1 (fan_preregistration.md, committed 2026-12-03) stays in force except for the two changes below. Version 1 and its results are kept and will be reported.

## 1. What happened under version 1

The version-1 protocol (input = Z axis, chosen as in fan_axis_choice.md) was run in full on 2026-12-04 (results/fan_prereg_*; script fan_prereg_eval.py).

- The int8 source models reached only 61.4% mean accuracy on the source test round (S0 s1 round 6; seeds 59.5, 65.4, 61.8, 59.7, 60.8%; chance 33.3%).
- For every seed checked, the best validation epoch was the first one. Models trained on rounds 1–4 did not transfer to rounds 5–6.
- With a source model this poor, the version-1 target results (S0s2: M0 36.0%, M3L1 45.5%; F4: M0 36.0%, M3L1 65.2%) cannot test the method. They are archived and will be reported as uninformative.

Version 1 did not set a minimum source accuracy. This was an omission, and version 2 adds one.

## 2. Diagnosis (S0 s1 source data only)

A leave-one-round-out test was run on S0 s1 only, with no target data: train on 5 rounds, test on the held-out round, 6 times. The classifier was logistic regression on 64 log band powers of each mean-removed, max-abs-scaled 1024-sample window. Mean accuracy for each single-channel input:

| Input channel | Mean held-out-round accuracy |
|---|---|
| X | 69.1% |
| Y | 84.5% |
| Z (version 1) | 82.5% |
| X+Y | 74.5% |
| X−Y | 72.3% |
| X+Y+Z | 93.5% |

All three axes as separate channels gave 92–100%, but that would need a three-channel model, which differs from the paper's single-channel model and MCU implementation.

## 3. Changes in version 2

1. **Input channel:** the sum of the three ADXL345 axes, X+Y+Z, sample by sample. This is still one channel. Model, pre-processing, training, quantisation and methods are unchanged. The choice rests on Section 2, which used source data only.
2. **Source gate:** first train the 5 source models and evaluate them on the source only (script fan_prereg_eval_v2.py --source-only), without loading any target data.
   - If the mean int8 accuracy on the source test round (S0 s1 round 6) is at least 90%, evaluate the targets exactly as in version 1, Sections 5–9.
   - Otherwise, stop. Do not evaluate the targets. Strengthen the faults and re-record under a version 3.

Everything else in version 1 is unchanged. This covers the classes, source split (rounds 1–4 / 5 / 6), targets (S0s2, F4, F1), calibration data (first consecutive healthy windows of each round's calibration segment), methods (M0, M1, M3, M3L1, B1, B2* with α = 0.1 from the paper), metrics, the four success criteria, the predictions and full reporting. F1 and the later on-board experiments will use the same X+Y+Z input.

## 4. Disclosure

The analyst saw the version-1 target accuracies before writing version 2. The change in Section 3 was chosen by the source-only test in Section 2. The target results played no part in the choice.
