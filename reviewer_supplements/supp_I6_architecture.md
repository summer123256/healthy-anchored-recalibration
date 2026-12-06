# Supplement I6: does the result depend on the depthwise-separable architecture?

## Question

The paper's network uses depthwise-separable convolutions after the first layer. Is the advantage of first-layer healthy-anchored recalibration specific to this compact design? Or does it carry over to a network with ordinary convolutions?

## What was done

The full pipeline was rerun with the model "tiny_std". It is the paper's network with every depthwise-separable block (3-tap depthwise + 1×1 pointwise) replaced by an ordinary 3-tap convolution. These are kept unchanged:

- the first layer (16 filters, 64 taps, stride 8);
- the channel widths (16-32-32-64);
- pooling;
- the global average pooling (GAP) head.

This roughly doubles the weights, from about 5.5 k to about 12.4 k convolution and linear weights, counted from the layer shapes.

Everything else is the same as in the paper:

- data splits;
- max-abs int8 input;
- 60 epochs;
- int8 quantization;
- 5 seeds × 4 source scenarios, that is 20 newly trained models;
- targets, methods and the no-shift check E0.

Script: supp_retrain_variant.py --variant tiny_std. Rows: supp_tiny_std_rows.csv. Per-target means next to the paper values: supp_tiny_std_summary.csv.

## Results

Accuracy change relative to M0, in percentage points, mean over 5 seeds. Paper values (depthwise-separable network) are in parentheses. The groups are as in the paper: development C1, C2-1HP, P1; held-out C2-2HP, C2-3HP, P2, P3; JNU J1, J2.

| Method | No shift (E0, 4 sources) | Development targets | Held-out targets | JNU |
|---|---|---|---|---|
| M1 conventional recalibration | −41.8 (−41.2) | −6.4 (−6.5) | −33.5 (−32.9) | −16.5 (−15.1) |
| M3 healthy-anchored, all layers | −0.5 (−1.6) | +3.1 (+2.9) | −7.3 (−8.6) | −10.7 (−4.2) |
| **M3L1 healthy-anchored, first layer** | **−0.2** | **+10.3 (+8.8)** | **+5.1 (+0.2)** | **+0.1 (+0.3)** |
| B1 DUA | – | −7.3 (−6.5) | −34.4 (−33.0) | −16.7 (−14.8) |
| B2 α-BN | – | −4.2 (−5.7) | −31.5 (−33.3) | −14.5 (−12.3) |

Per-target change of M3L1 vs M0 (tiny_std / paper):

| Target | C1 | C2-1HP | P1 | C2-2HP | C2-3HP | P2 | P3 | J1 | J2 |
|---|---|---|---|---|---|---|---|---|---|
| tiny_std | −4.5 | +7.2 | +28.1 | +7.6 | +8.8 | −0.1 | +4.0 | −0.5 | +0.6 |
| Paper | −7.0 | −2.0 | +35.4 | −3.8 | −0.2 | 0.0 | +4.9 | +2.7 | −2.1 |

**Worst cases.** These are counted over the 45 (shifted target × seed) pairs:

| | M1 | M3 | M3L1 | B1 | B2 |
|---|---|---|---|---|---|
| Worst single loss (pts) | −60.8 | −40.6 | **−9.5** | −60.9 | −61.0 |
| Pairs with loss > 5 pts | 35 | 18 | **4** | 34 | 32 |

Three of the four M3L1 losses above 5 points are on C1. There the source model is already near chance: M0 is 17.1 %. The fourth is one JNU seed on J2 (−7.3).

On the no-shift check, M3L1 changed accuracy by −0.2 on average. Its worst seed was −1.2, on JNU.

The new source models are about as accurate as the paper's. For example, C2-1HP is 89.5 vs 90.4 and P1 is 46.7 vs 46.8. They are better on JNU: J1 is 96.1 vs 88.9 and J2 is 66.8 vs 51.2.

## Conclusion

With ordinary convolutions the picture is the same as in the paper, and slightly more favorable to the proposed method:

- conventional recalibration and the two batch-norm baselines lose 31–42 points on no-shift and held-out targets;
- recalibrating all layers with the healthy anchor (M3) still loses 7–11 points on held-out and JNU targets;
- first-layer healthy-anchored recalibration leaves the no-shift case unchanged and improves the held-out mean by 5.1 points.

The benefit is therefore not tied to the depthwise-separable design. Two things carry over:

- the effect of restricting recalibration to the first layer;
- the effect of anchoring it on healthy data.

M2 (conventional recalibration on a class-mixed stream) is an idealized reference that is normally unavailable in the field. It is included in the rows file only.
