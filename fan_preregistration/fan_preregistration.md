# Pre-registration: fan-rig validation of M3L1

Date: 2026-12-03 (committed before any model is trained or evaluated on the fan data)

This document fixes the data, protocol and success criteria for the cooling-fan experiment before the formal data are recorded and before any classifier is trained on fan data. Nothing below will be changed after fan results are seen. Any deviation will be reported as a deviation.

## 1. Rig

- Machine: 9-blade axial cooling fan (宝璋 L12 router cooling stand), aluminium plate.
- Sensor: ADXL345 (GY-291), SPI, ODR 3200 Hz, ±16 g full resolution, mounted at position P1 with 3M 5906 tape.
- Acquisition: STM32F103C8T6, FIFO-based reading, UART to PC (fan_collect.py), int16 per axis.
- Classes (3): Normal; Imbalance (1.75 cm × 4 cm electrical tape wrapped on the marked blade, starting 1.75 cm from the tip); Looseness (bottom-right fan screw removed).
- Pilot recordings (all recordings made before this date, and a short 10 s-per-class gear-2 check on 2026-12-03) are used only to check that the faults are visible and to fix the fault specifications. They are excluded from all evaluation.
- A 30 s fan-off recording (board powered, fan unplugged) is made on the S0 s1 day; it is used only for the axis choice in Section 3.

## 2. Domains

| Domain | Condition | Role |
|---|---|---|
| S0 s1 | gear 4, original mounting, day 1, 6 rounds | source (training) |
| S0 s2 | gear 4, original mounting, another day, 3 rounds | target, no intended shift (control) |
| F4 | gear 2 (two button presses after power-up), original mounting, 4 rounds | target, speed shift |
| F1 | gear 4, same sensor removed and re-mounted at P1 on a 1 mm silicone pad | target, re-mounting shift |

Each round records the three classes for 30 s each in rotating order (N-I-L / I-L-N / L-N-I), after a 10 min warm-up and a 1 min wait after every power-up.

## 3. Pre-processing (identical to the paper)

- One axis is used. It is chosen using S0 s1 training rounds only: the axis with the largest ratio of Normal-class RMS to the RMS of a fan-off recording. The choice is recorded before any target data are opened.
- Windows of 1024 samples, hop 512, per-window mean removal and max-abs scaling.
- Nominal sampling rate 3200 Hz is used everywhere; no resampling.

## 4. Source model

- Same architecture, training recipe, int8 quantisation and 5 training seeds as the paper.
- S0 s1 rounds 1–4: training; round 5: validation (early stopping); round 6: source test.

## 5. Calibration data (healthy only)

- F4 and F1: the 32 consecutive windows at the start of the Normal calibration segment recorded before each test round; each test round is evaluated with the calibration from its own segment.
- S0 s2: the first 32 consecutive windows of the round-1 Normal segment; that segment is then excluded from testing.
- No fault data are used for calibration.

## 6. Methods compared (settings unchanged from the paper)

M0, M1, M3, M3L1, and B2* with the α already fixed in the paper. No parameter is tuned on fan data.

## 7. Metrics

Accuracy (primary), macro-F1, false-alarm rate (Normal predicted as fault), missed-detection rate (fault predicted as Normal), mean ± s.d. over the 5 seeds, reported per target. First-layer R² is computed with the test of Section 5.4 of the paper.

## 8. Success criteria (same four as Section 4.5, applied to the three fan targets, all held-out)

1. M3L1 is at least M0 − 5 points on every fan target.
2. M3L1 is better than M1 on at least 2 of the 3 fan targets.
3. The mean gain of M3L1 over M0 across the three fan targets is at least 3 points.
4. The mean of M3L1 across the three fan targets is not below that of M0.

## 9. Predictions

- S0 s2 (no intended shift): M3L1 within ±2 points of M0.
- A positive gain of M3L1 over M0 is expected on a target only when its first-layer R² is high; where R² is low, no gain is expected.

## 10. Reporting

All results are reported whether or not the criteria are met, per target and per seed.
