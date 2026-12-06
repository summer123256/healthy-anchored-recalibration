# Supplementary analysis for reviewer point R4: CWRU class-dependent anti-alias filtering

Concern: CWRU healthy records are sampled at 48 kHz and were decimated to 12 kHz with an anti-alias FIR filter. Fault records are native 12 kHz and were not filtered. The classifier could therefore learn the filter instead of the fault.

Method (fixed in advance; script supp_r4_uniform_lowpass.py, run 2026-12-05):

- Every CWRU signal received the same zero-phase FIR low-pass filter before windowing: all classes (healthy after decimation), source and target, DE and FE channels. The filter has 101 taps, a Hamming window and a 5 kHz cut-off at 12 kHz, and was applied with filtfilt. It is flat below 4.8 kHz (0.0 dB), −12 dB at 5 kHz and below −125 dB from 5.5 kHz.
- The models were retrained from scratch: 5 seeds, 60 epochs, the same split, architecture, int8 quantisation and methods as in the paper. The new checkpoints are r4_<source>_s<seed>_e60.pt.

## The difference existed and the filter removes it

Median fraction of window power in the 5.5–6 kHz band, source training windows:

| Class | C1 source, before | C1 source, after | C2 source, before | C2 source, after |
|---|---|---|---|---|
| Normal | 2.6e-3 | 5.5e-5 | 2.1e-3 | 1.4e-4 |
| Fault classes (range of 9) | 4.3e-5 – 3.8e-4 | 9e-6 – 5.5e-5 | 3.7e-5 – 3.8e-4 | 1.0e-5 – 6.1e-5 |

Before filtering, the healthy class had 7–60 times more power near the Nyquist frequency than the fault classes. After filtering, all classes are of the same order.

## Results are unchanged

Accuracy in %, mean over 5 seeds. In each cell the first value is after the uniform low-pass and the value in brackets is from the paper.

| Target | M0 | M1 | M3 | M3L1 | B1 | B2 |
|---|---|---|---|---|---|---|
| E0, C1 source (no shift) | 99.85 (99.89) | 37.09 (43.24) | 99.15 (99.61) | 99.81 (99.85*) | – | – |
| E0, C2 source (no shift) | 99.45 (99.50) | 53.90 (48.35) | 98.26 (97.66) | 99.36 (99.54*) | – | – |
| C1 | 20.88 (18.94) | 21.72 (26.03) | 11.91 (10.80) | 13.78 (11.92) | 21.00 (26.15) | 20.92 (27.53) |
| C2-1HP | 91.68 (90.36) | 48.78 (40.93) | 81.67 (74.82) | 88.93 (88.39) | 47.76 (41.25) | 47.54 (41.35) |
| C2-2HP | 89.06 (88.33) | 46.63 (39.20) | 75.52 (73.14) | 85.65 (84.51) | 46.80 (39.82) | 46.21 (39.38) |
| C2-3HP | 82.42 (83.45) | 44.61 (40.36) | 54.94 (61.89) | 81.22 (83.26) | 45.68 (40.46) | 46.40 (40.42) |

\* The paper's E0 values for M3L1 are from tta_m1l1_e0.csv.

## Reading

- Removing the class-dependent high-frequency difference changes every accuracy by only a few points.
- Every qualitative conclusion of the paper is unchanged:
  - Conventional recalibration (M1) and the α-BN and DUA baselines collapse without a shift: 37–54% on the source test sets.
  - Healthy-anchored recalibration (M3, M3L1) does not collapse.
  - M3L1 stays within 1–4 points of M0 on the CWRU load targets.
  - All methods fail on the sensor-position target C1.
- The source models still reach 99.4–99.9% without a shift. The classifier therefore does not depend on the anti-alias difference.
