# Supplementary analysis for reviewer point E6: α-BN cannot be both safe and useful without per-site tuning

All numbers are means over 5 seeds of the paper's int8 models (checkpoints tta_<source>_s<seed>_e60.pt). They were recomputed on 2026-12-04 with supp_e6_alpha_tradeoff.py (sources C1, C2, PU, JNU). Every value that the paper's stored results also contain (435 seed-level values) was reproduced exactly. Entries are changes in accuracy relative to no adaptation (M0), in percentage points. "No shift" is the E0 protocol: calibrate on healthy source windows and test on the source test set. α = 1 is conventional recalibration (M1).

## Change without a shift (should be ≈ 0)

| Method | CWRU C1 source | CWRU C2 source | PU source | JNU source | Worst |
|---|---|---|---|---|---|
| M3L1 (ours, no parameter) | −0.04 | +0.05 | −0.02 | 0.00 | −0.04 |
| α-BN, α = 0.05 | −4.07 | −4.72 | −0.26 | −4.53 | −4.72 |
| α-BN, α = 0.1 (B2*) | −17.99 | −16.88 | −2.66 | −10.47 | −17.99 |
| α-BN, α = 0.2 | −48.75 | −40.41 | −12.72 | −19.53 | −48.75 |
| α-BN, α = 0.3 | −58.01 | −48.07 | −20.12 | −25.86 | −58.01 |
| α-BN, α = 0.5 | −60.26 | −51.42 | −24.22 | −29.61 | −60.26 |
| α-BN, α = 0.7 | −59.71 | −51.15 | −24.29 | −30.78 | −59.71 |
| α-BN, α = 1 (M1) | −56.65 | −51.10 | −24.61 | −32.42 | −56.65 |

## Gain under a shift (should be > 0)

| Method | Development targets (C1, C2-1HP, P1) | Held-out targets (C2-2HP, C2-3HP, P2, P3) | JNU (J1, J2) |
|---|---|---|---|
| M3L1 | +8.82 | +0.22 | +0.30 |
| α = 0.05 | +8.45 | −1.96 | +1.11 |
| α = 0.1 (B2*) | +11.30 | −6.59 | −0.59 |
| α = 0.2 | +5.36 | −20.56 | −4.94 |
| α = 0.3 | −1.22 | −29.52 | −8.62 |
| α = 0.5 | −5.70 | −33.34 | −12.28 |
| α = 0.7 | −5.95 | −33.14 | −14.03 |
| α = 1 (M1) | −6.52 | −32.95 | −15.18 |

Per-target values are in supp_e6_alpha_tradeoff_table.csv, and seed-level values in supp_e6_alpha_rows_all.csv.

## Reading

- Every value of α loses accuracy when there is no shift. Even α = 0.05 loses 4.7 points on one source, and the tuned B2* (α = 0.1) loses 18 points. M3L1 changes no-shift accuracy by at most 0.05 points.
- On the held-out targets, every α has a negative mean gain. M3L1 is the only method with a non-negative mean (+0.22).
- Where α-BN does better (to be stated):
  - α = 0.1 has a higher mean gain on the development targets (+11.3 vs +8.8).
  - α = 0.05 beats M3L1 on C1 (+8.8 vs −7.0), P3 (+8.2 vs +4.9) and J2 (+6.2 vs −2.1).
  - In every case these gains come with no-shift losses of 4–18 points. A site does not know in advance whether a shift occurred, so α would have to be tuned with labels that a healthy-only site does not have.
