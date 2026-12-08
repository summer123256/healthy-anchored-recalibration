# Pre-registration, version 3: fan-rig validation of M3L1

Date: 2026-12-07. This version is committed before any version-3 data are recorded.

Versions 1 and 2 (fan_preregistration.md, fan_preregistration_v2.md) and all their data are archived unchanged in data/fan_v1v2. Their results will be reported. Version 3 re-records every domain at a new, fixed position with a stricter handling protocol. Nothing below will be changed after version-3 data are seen. Any deviation will be reported as a deviation.

## 1. What happened under version 2

The version-2 source gate failed (results/fan_prereg_v2_source.json):

- Validation accuracy on S0 s1 round 5 was 95.5–99.5 % for the five seeds.
- Accuracy on the source test round (round 6) was only 63.4, 69.9, 79.8, 79.9 and 76.0 % (mean 73.8 %, gate 90 %).

As the protocol required, no version-2 target was evaluated.

## 2. Diagnosis

The diagnosis used source data and pilot recordings only. No target data were used.

1. **Most errors were Normal predicted as Imbalance.** A logistic-regression proxy on 64 log band powers (X+Y+Z input, trained on rounds 1–4) gave this confusion on round 6:
   - 33 of 186 Normal windows were called Imbalance;
   - fewer than 3 % of Imbalance or Looseness windows were misclassified.
2. **Moving the stand alone changed the Normal signal.** In a placement test (2026-12-04, Normal only, not part of any dataset):
   - three 30 s recordings with the stand left in place (A1–A3) were all classified as Normal, apart from 0–10 windows;
   - three recordings after lifting and replacing the stand (B1–B3) gave 22, 1 and 68 of 186 windows classified as Imbalance.
3. **The handling differed between classes.** Imbalance segments always followed handling of the fan (applying tape). Normal segments were often recorded back to back without moving the stand. The model could therefore partly learn "the stand was just disturbed" instead of the fault.
4. **Looseness varied between rounds.** The 19–23 Hz band power of the Looseness segments varied between rounds, from 1.8 to 8.2 dB, while the Normal segments stayed at 1.2–2.4 dB. The screw state was not reproduced consistently.

## 3. Changes in version 3

1. **Fixed position.**
   - The stand is placed on the living-room walnut table (the table used for versions 1 and 2), at least 10 cm from the table edges.
   - Two heavy books (about 2–3 cm thick) lie flat on the table as stops: one behind the stand and one to its right.
   - Before every segment, the stand is set back so that both back legs touch the back book and the front-right leg touches the right book.
   - The aluminium plate overhangs the books without touching them. Apart from these leg–book contacts, the stand touches only the table, and the plate, the sensor and the cables touch nothing.
   - The outer corners of both books are marked on the table, and the books' position is checked against the marks before every segment.
   - The books and marks stay in place until all version-3 recordings are finished.

   Revision note (2026-12-07, before any version-3 data were recorded): the first draft placed the stand in a corner of a study cabinet, with book stops against the walls. This was abandoned because the cabinet board resonated audibly with the fan running.
2. **The same handling before every segment, for every class.** Before every segment:
   - unplug the fan;
   - set the class state;
   - check that the books are on their marks;
   - move the stand 1–2 cm away from the books and set it back against them;
   - take the hands off and plug the fan in;
   - set the gear;
   - wait 1 min, then record 30 s.

   This is done even when the class state does not change.
3. **Reproducible faults.**
   - Imbalance: unchanged (1.75 cm × 4 cm electrical tape on the marked blade).
   - Looseness: the bottom-right fan screw is removed completely. For Normal it is screwed in until it stops, without extra force. The other three screws are not touched.
4. **More source rounds.** S0 s1 has 8 rounds. Rounds 1–6 are used for training, round 7 for validation (early stopping) and round 8 as the source test.

   The class order is: N-I-L, I-L-N, L-N-I, N-L-I, I-N-L, L-I-N, N-I-L, I-L-N.

## 4. Unchanged from versions 1 and 2

- Sensor ADXL345 at position P1 on 3M 5906 tape, 3200 Hz, ±16 g.
- Input X+Y+Z (one channel).
- 1024-sample windows with per-window mean removal and max-abs scaling.
- Model "tiny", 60 epochs, int8, 5 seeds.
- 30 s segments.
- Calibration uses 32 consecutive healthy windows per layer, with no shuffling and no fault data.
- Methods M0, M1, M3, M3L1, B1 and B2* (α = 0.1 from the paper). No parameter is tuned on fan data.
- Metrics, the four success criteria and the predictions of version 1, Sections 7–9.
- Full reporting.

## 5. Domains and recording order

| Domain | Condition | Rounds | Role |
|---|---|---|---|
| S0 s1 | gear 4, session 1 | 8 (3 segments each) | source |
| S0 s2 | gear 4, session 2 (see below), same mounting | 3 | target, no intended shift; round-1 Normal segment = calibration, excluded from testing |
| F4 | gear 2 | 4 (Normal calibration segment + 3 test segments each) | target, speed shift |
| F1 | gear 4, sensor removed and re-mounted at P1 on a 1 mm double-sided silicone pad | 4 (as F4) | target, re-mounting shift |

The order is:

1. S0 s1;
2. source gate (Section 6);
3. F4;
4. S0 s2 as a separate session on the same day, starting at least 3 h after the last S0 s1 segment. Before it, the fan is unplugged for at least 1 h and the stand is lifted off the table and set back against the books;
5. F1 last, because re-mounting the sensor cannot be undone.

Each session (S0 s1, F4, S0 s2, F1) starts with a 10 min warm-up.

Revision note (2026-12-08, before any version-3 data were recorded): S0 s2 was first planned for a later day. It was moved to a later session on the same day so that all version-3 data can be recorded on one day. This makes S0 s2 a weaker no-shift control than a different-day session, and it will be reported as a same-day control.

## 6. Source gate and stopping rule

After S0 s1 is recorded, the 5 source models are trained and evaluated on the source only, without recording or opening any target data.

- If the mean int8 accuracy on round 8 is at least 90 %, the targets are recorded and evaluated as specified above.
- If it is below 90 %, the fan experiment stops. No target is recorded, no version 4 is made, and versions 1–3 are reported as an unsuccessful attempt to build a usable rig.

## 7. Disclosure

Before writing this version, the analyst had seen:
- the version-1 target accuracies;
- the version-2 source results;
- the placement-test recordings.

No version-2 target was evaluated. The changes in Section 3 address the problems found in Section 2. They do not use any target result.
