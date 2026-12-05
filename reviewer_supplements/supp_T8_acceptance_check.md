# Supplementary analysis for reviewer points T8, E8 and E9: can a healthy-only check detect a failed calibration?

Question: when M3L1 makes things worse (C1, some seeds on the CWRU load targets, J2), can the device detect this without fault labels and fall back to the factory parameters?

Rule tested (fixed before looking at its effect, with no tunable threshold): after calibration, compute the fraction of the healthy calibration windows that the model classifies as healthy. Accept the calibration if this fraction does not decrease relative to M0. Otherwise keep M0.

Data: the healthy-rate diagnostic and the accuracies the paper already stored (tta_<source>_diag.csv, tta_<source>_main.csv; 5 seeds, 9 targets). Nothing was retrained.

| | M3L1 always applied | M3L1 with the acceptance rule |
|---|---|---|
| Mean change vs M0, 7 main targets | +3.9 | +1.4 |
| Mean change vs M0, held-out targets | +0.22 | −0.56 |
| Worst single seed vs M0 | −14.7 | −14.7 |
| (target, seed) pairs losing more than 5 points | 7 | 7 |

Values are in percentage points.

## Reading

- The rule caught none of the 7 large losses. It rejected several useful calibrations on P1, P2 and P3, and so lowered the mean gain.
- The reason is structural. M3L1 aligns the healthy data to the healthy source statistics, so after calibration the healthy windows are almost always classified as healthy (healthy rate 0.94–1.00 on every target except J2). The failures of M3L1 come from fault windows being moved into the wrong class. Healthy data alone cannot reveal this.
- Conclusion for the reply: a label-free acceptance check based on healthy data has a fundamental limit and is reported as a limitation. In practice, a calibration should be verified with at least one known fault recording, or with the first-layer R² test of Section 5.4 when labelled data are available. We did not search further rules on the target results, because that would tune the safeguard on the test data.
