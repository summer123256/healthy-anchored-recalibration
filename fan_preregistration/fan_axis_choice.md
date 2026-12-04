# Fan rig: pre-registered axis choice (Section 3 of fan_preregistration.md)

Date: 2026-12-04. Recorded before any target data (S0 s2, F4, F1) were opened for analysis.

Data used: S0 s1 Normal segments of rounds 1–4 (files 20261203_104443, _120101, _123556, _132007) and the 30 s fan-off recording (S0_Normal_s1_20261203_092830, board powered, fan unplugged).

| Axis | Normal RMS (LSB) | Fan-off RMS (LSB) | Ratio |
|---|---|---|---|
| X | 5.63 | 4.71 | 1.20 |
| Y | 4.53 | 4.35 | 1.04 |
| Z | 17.91 | 8.04 | 2.23 |

RMS = standard deviation after mean removal, averaged over the four Normal segments.

Chosen axis: **Z** (largest ratio). This axis is used for all fan analyses.

Collection notes (deviations and events, for the record):
- F4 round 2 was first started on 2026-12-03 and interrupted overnight; its three segments (F4_Normal_calib_20261203_141657, F4_Normal_test_20261203_141831, F4_Imbalance_test_20261204_090036) were moved to data/fan_trial and excluded; round 2 was re-recorded in full on 2026-12-04 after a 10 min warm-up.
- S0 s1 round 2 Normal segment 20261203_112140 was discarded (table bumped during recording) and re-recorded (20261203_120101).
- To reduce tape changes, S0 used the order N-L-I / I-N-L / L-N-I / I-L-N / N-L-I / I-L-N (s1) and I-N-L / L-N-I / I-L-N (s2); adjacent same-class segments across rounds were recorded back to back without power cycling.
- F4 round order: calib, then L-N-I / N-I-L / I-L-N / L-N-I; F4 round 3 Normal test and round 4 calib were recorded back to back.
