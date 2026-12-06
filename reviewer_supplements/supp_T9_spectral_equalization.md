# Supplementary analysis for reviewer point T9: input spectral equalization as a baseline

Question: why not equalise the input spectrum of the target signal back to the source spectrum, instead of recalibrating the network?

## Method

All settings were fixed in advance; nothing was tuned on target data. The script is supp_t9_spectral_eq.py, run 2026-12-05 with the paper's int8 models, 5 seeds, no retraining.

1. **Source reference spectrum:** the mean power spectrum of up to 1000 healthy source training windows, after mean removal.
2. **Target spectrum:** the mean power spectrum of 32 healthy target calibration windows. This is the same number of healthy windows as M3L1 uses.
3. **Per-band gain:** the 513 FFT bins are split into K equal bands. In each band the gain is g = sqrt(source power / target power), limited to [1/4, 4], the same limits as the M3L1 first-layer gains.
4. **Applying the gain:** each target test window is mean-removed, transformed by FFT, multiplied by g and inverse-transformed. It then passes through the paper's unchanged pre-processing and the uncalibrated int8 model (M0).

Results are reported for two band counts: K = 32 (EQ32) and K = 8 (EQ8).

The re-run reproduced all 90 stored seed-level M0 and M3L1 values exactly.

## Results

Accuracy in %, mean over 5 seeds. E0 is the no-shift case, averaged over the 4 sources.

| Target | M0 | M3L1 | EQ32 | EQ8 |
|---|---|---|---|---|
| E0 (no shift) | 99.12 | 99.11 | 99.05 | 98.96 |
| C1 | 18.94 | 11.92 | 17.56 | 23.70 |
| C2-1HP | 90.36 | 88.39 | 94.66 | 94.41 |
| C2-2HP | 88.33 | 84.51 | 92.72 | 92.23 |
| C2-3HP | 83.45 | 83.26 | 87.59 | 88.28 |
| P1 | 46.84 | 82.28 | 69.10 | 60.21 |
| P2 | 99.84 | 99.80 | 99.86 | 99.87 |
| P3 | 75.08 | 80.00 | 80.95 | 82.40 |
| J1 | 88.90 | 91.61 | 90.93 | 89.36 |
| J2 | 51.19 | 49.07 | 34.30 | 50.33 |

Change relative to M0, in percentage points:

| Method | No shift, worst source | Development targets | Held-out targets | JNU |
|---|---|---|---|---|
| M3L1 | −0.04 | +8.82 | +0.22 | +0.30 |
| EQ32 | −0.23 | +8.39 | +3.60 | −7.43 |
| EQ8 | −0.62 | +7.39 | +4.02 | −0.20 |

## Reading

- **No shift.** Like M3L1, input equalisation anchored on healthy data does not cause the no-shift collapse seen with the conventional and α-BN, DUA and TENT baselines. It changes no-shift accuracy by at most 0.62 points.
- **Where equalisation is better.** It does better than M3L1 on the CWRU load targets (C2-1HP to C2-3HP, +4 to +8 points over M3L1), on C1 and on P3. Its mean gain on the held-out targets is higher (+3.6 or +4.0, against +0.22).
- **Where M3L1 is better.** It does much better on P1 (82.3 vs 69.1 / 60.2) and on J1. EQ32 fails on J2 (34.3, against 49.1 for M3L1 and 51.2 for M0).
- **Neither method dominates.**
- **Interpretation.** Both methods apply the same principle from the paper, namely gain correction anchored on healthy data:
  - M3L1 corrects the gains of the learned first-layer channels and folds the correction into the integer weights, so inference cost does not change.
  - Equalisation corrects fixed frequency bands at the input, and needs a forward and an inverse FFT for every window.
  
  On the STM32F103 this extra cost is a few milliseconds and a buffer of a few kB. That is small next to the 106 ms inference, so the cost argument is weak, and we do not rely on it.
- **Conclusion for the reply.** Input spectral equalisation anchored on healthy data is a competitive alternative. Combining it with M3L1 is a natural item for future work. The results support the paper's central claim that healthy-only recalibration must be anchored on healthy statistics. They do not support a claim that first-layer recalibration is better than input equalisation.
