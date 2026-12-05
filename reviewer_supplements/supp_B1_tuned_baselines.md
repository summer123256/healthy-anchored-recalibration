# Supplementary analysis for reviewer point B1: are the TENT and DUA baselines under-tuned?

Concern: the paper ran DUA without augmentation and TENT for one epoch at a fixed learning rate, so the baselines may be under-tuned.

Method: the paper's int8 models and code were used without retraining (5 seeds, script supp_b1_baselines.py, run 2026-12-04/05). As in the paper, all methods see healthy target windows only.

- **TENT (B3):** 6 settings, learning rate 1e-4, 1e-3 or 1e-2, crossed with 1 or 5 epochs.
- **DUA (B1):** run as in the paper, and also with augmentation (B1_aug). For B1_aug, each incoming window is expanded into 16 augmented copies (random circular shift, random sign, amplitude 0.8–1.2, small additive noise), and the statistics of these copies update the decaying-momentum estimate.
- **Selection rule:** the TENT setting is chosen by the best mean accuracy on the development targets (C1, C2-1HP, P1). This is the same rule the paper used to choose the first-layer restriction and the α of B2*.

The re-run reproduced all 180 stored seed-level values of M0, M3L1, B1 and B3 (lr 1e-3, 1 epoch) exactly.

Changes in accuracy are relative to M0, in percentage points, as means over 5 seeds. "No shift" is the E0 protocol on each source.

| Method | No shift, mean of 4 sources | No shift, worst source | Development targets | Held-out targets | JNU (J1, J2) |
|---|---|---|---|---|---|
| M3L1 (ours) | −0.00 | −0.04 | +8.82 | +0.22 | +0.30 |
| DUA (B1, paper) | −41.54 | −58.62 | −6.45 | −32.97 | −14.80 |
| DUA + augmentation | −41.55 | −59.09 | −6.50 | −33.54 | −14.67 |
| TENT lr 1e-4, 1 ep | −41.13 | −58.25 | −5.96 | −33.06 | −16.23 |
| TENT lr 1e-4, 5 ep | −41.17 | −58.28 | −5.93 | −33.08 | −16.26 |
| **TENT lr 1e-3, 1 ep (paper; selected on development targets)** | −41.26 | −58.29 | −5.85 | −33.01 | −16.48 |
| TENT lr 1e-3, 5 ep | −41.38 | −58.19 | −5.99 | −32.77 | −16.69 |
| TENT lr 1e-2, 1 ep | −42.02 | −58.29 | −6.72 | −33.01 | −16.45 |
| TENT lr 1e-2, 5 ep | −44.40 | −60.36 | −10.44 | −36.81 | −18.83 |

Per-target values are in supp_b1_summary_table.csv. Seed-level values are in supp_b1_rows_all.csv.

## Reading

- The selection rule picks the setting the paper already used (lr 1e-3, 1 epoch). Among the six settings, the mean gain on the development targets varies by only 1.1 points between the five lower-learning-rate settings, and the highest learning rate is clearly worse.
- Augmentation does not change DUA: every summary value is within 0.6 points of the unaugmented version.
- No setting of either baseline avoids the collapse without a shift: the mean loss is 41–44 points, and the worst source loses 58–60 points. No setting has a non-negative mean on the held-out targets either. M3L1 changes no-shift accuracy by at most 0.05 points and is the only method with a non-negative held-out mean.
- Explanation, consistent with Section 3 of the paper: with healthy-only data, both baselines align healthy statistics to the all-class source statistics (DUA) or minimise prediction entropy on healthy windows (TENT). Either way the classifier is pushed away from the healthy class. Tuning the learning rate, the number of epochs or the augmentation does not remove this bias.
- Stated for completeness: on C1 and P1 all baselines gain over M0 (C1 +5 to +8, P1 +12 to +23), and on C1 they do better than M3L1 (−7.0). These gains come with the no-shift losses above.
