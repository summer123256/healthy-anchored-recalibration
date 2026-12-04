# Supplementary analysis for reviewer point T7: calibration with consecutive (time-contiguous) windows

Question: in the paper, the 32 healthy calibration windows were drawn in shuffled order from the healthy calibration data. At a site the windows arrive consecutively and neighbouring windows are correlated. Does the result still hold?

Method: we used the paper's int8 models (5 seeds, checkpoints tta_<source>_s<seed>_e60.pt) and code without retraining (script supp_t7_consecutive.py, run 2026-12-04). M3L1 was calibrated in two ways:

- **Shuffled:** as in the paper. This reproduced all 90 stored M0 and M3L1 values exactly.
- **Consecutive:** 32 consecutive windows (hop 512 samples, i.e. about 1–2 s of signal), starting at 5 positions spread evenly over the healthy calibration data (start, 1/4, 1/2, 3/4, end).

Accuracy in %, mean over 5 seeds (consecutive: also over the 5 start positions). E0 is the no-shift case: the source test set calibrated with healthy source windows.

| Target | M0 | M3L1 shuffled (paper) | M3L1 consecutive | Consecutive − shuffled | SD over start positions |
|---|---|---|---|---|---|
| E0 (4 sources) | 99.12 | 99.11 | 98.98 | −0.13 | 0.12 |
| C1 | 18.94 | 11.92 | 12.15 | +0.23 | 1.26 |
| C2-1HP | 90.36 | 88.39 | 88.48 | +0.09 | 0.28 |
| C2-2HP | 88.33 | 84.51 | 84.54 | +0.02 | 0.35 |
| C2-3HP | 83.45 | 83.26 | 83.33 | +0.08 | 0.74 |
| P1 | 46.84 | 82.28 | 80.08 | −2.20 | 2.53 |
| P2 | 99.84 | 99.80 | 99.63 | −0.17 | 0.20 |
| P3 | 75.08 | 80.00 | 80.01 | +0.01 | 3.88 |
| J1 | 88.90 | 91.61 | 91.59 | −0.02 | 0.30 |
| J2 | 51.19 | 49.07 | 49.72 | +0.65 | 1.22 |

"SD over start positions" is the standard deviation over the 5 start positions within one seed, averaged over seeds.

## Reading

- On every target, consecutive calibration gives on average the same accuracy as shuffled calibration, within 2.2 points (largest difference: P1, −2.2). The conclusions of the paper therefore hold when the 32 windows are recorded in one consecutive burst of 1–2 s.
- The moment at which the burst is recorded matters little: the SD over start positions is at most 3.9 points (P3) and below 1.3 points on 8 of 10 targets.
- Without a shift, consecutive calibration changes accuracy by −0.13 points on average. The largest single loss is 1.2 points (JNU, one seed).
- The losses of M3L1 against M0 on C1, the C2 targets and J2 already occur with shuffled calibration, as reported in the paper. They are not caused by consecutive windows.
- Practical note: on P1 and P3 the result varies more with the start position. Spreading the 32 windows over a longer time (for example one window every few seconds) costs no extra RAM on the MCU and would reduce this variation. This was not tested here.
