# Supplement T5: does the result depend on max-abs input normalization?

## Question

The paper scales each window to int8 by its maximum absolute value. Max-abs scaling is sensitive to single peaks. Would the conclusions hold with a different, energy-based normalization?

## What was done

The full pipeline was rerun with one change: each window was normalized by its RMS instead of its maximum. The window mean is removed, the window is divided by its integer RMS, multiplied by 32 and clipped to ±127, so the int8 standard deviation is about 32.

Everything else is the same as in the paper:

- data splits;
- the 1D-CNN ("tiny");
- 60 training epochs;
- int8 quantization;
- 5 seeds × 4 source scenarios (C1, C2, P, J), that is 20 newly trained models;
- the targets and methods (M0, M1, M2, M3, M3L1, B1, B2);
- the no-shift check E0.

Script: supp_retrain_variant.py --variant rms. Rows: supp_rms_rows.csv. Per-target means next to the paper values: supp_rms_summary.csv.

## Results

Accuracy change relative to M0 (no adaptation), in percentage points, mean over 5 seeds. Paper values are in parentheses.

| Method | No shift (E0, 4 sources) | Development targets | Held-out targets | JNU |
|---|---|---|---|---|
| M1 conventional recalibration | −45.9 (−41.2) | −10.4 (−6.5) | −38.3 (−32.9) | −11.4 (−15.1) |
| M3 healthy-anchored, all layers | −2.3 (−1.6) | +0.9 (+2.9) | −13.1 (−8.6) | −17.9 (−4.2) |
| **M3L1 healthy-anchored, first layer** | **+0.1** | **+7.6 (+8.8)** | **−0.3 (+0.2)** | **−1.0 (+0.3)** |
| B1 DUA | – | −10.0 (−6.5) | −38.1 (−33.0) | −11.2 (−14.8) |
| B2 α-BN | – | −6.5 (−5.7) | −34.0 (−33.3) | −9.7 (−12.3) |

Groups:
- Development targets: C1, C2-1HP, P1.
- Held-out targets: C2-2HP, C2-3HP, P2, P3.
- JNU: J1, J2.

Each group value is the mean of the per-target means.

Per-target change of M3L1 vs M0 (RMS variant / paper):

| Target | C1 | C2-1HP | P1 | C2-2HP | C2-3HP | P2 | P3 | J1 | J2 |
|---|---|---|---|---|---|---|---|---|---|
| RMS | −3.1 | −3.1 | +28.8 | −3.7 | −5.1 | 0.0 | +7.6 | +2.3 | −4.4 |
| Paper | −7.0 | −2.0 | +35.4 | −3.8 | −0.2 | 0.0 | +4.9 | +2.7 | −2.1 |

The new M0 accuracies are close to the paper's. For example, C2-1HP is 94.6 vs 90.4, P1 is 46.3 vs 46.8 and J1 is 90.6 vs 88.9. The normalization change did not produce a weaker or stronger source model that would explain the differences.

**Worst cases.** These are counted over the 45 (shifted target × seed) pairs:

| | M1 | M3 | M3L1 | B1 | B2 |
|---|---|---|---|---|---|
| Worst single loss (pts) | −78.0 | −62.2 | **−11.9** | −77.0 | −77.5 |
| Pairs with loss > 5 pts | 31 | 27 | **11** | 32 | 31 |

On the no-shift check, M3L1 changed accuracy by +0.1 on average. Its worst seed was −0.8, on JNU. For comparison, M1 averaged −45.9 and M3 had a worst seed of −12.1.

## Conclusion

The ranking of the methods does not depend on the normalization.

- With RMS scaling, conventional recalibration and the two baselines still lose 34–46 points on no-shift and held-out targets.
- Healthy-anchored first-layer recalibration is still the only method that leaves the no-shift case unchanged and keeps the held-out mean near zero.

We do not claim that M3L1 is loss-free under RMS scaling:

- the held-out mean moves from +0.2 to −0.3, and the JNU mean from +0.3 to −1.0;
- on the C2 load-shift targets, M3L1 loses 3–5 points on average, as it already did on C2-1HP and C2-2HP in the paper;
- the worst single seed loses 11.9 points (C2-3HP).

These losses are an order of magnitude smaller than those of every other unsupervised method tested. They are the same kind of limitation the paper already reports for load shifts.

M2 (conventional recalibration on a class-mixed stream) is an idealized reference that is normally unavailable in the field. It behaves as in the paper and is included in the rows file only.
