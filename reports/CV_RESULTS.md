# Computer vision: results by stage (2026-12-02, detail readers added 2026-12-07, clean new-fight test 2026-12-08)

| Stage | Score | 95% range | Compare with | Start time |
|---|---|---|---|---|
| Back-attack detector, per frame (ROC-AUC, 58 fights, one fight held out) | 0.79 | 0.75 to 0.84 ([how](detector_range.md)) | 0.50 guessing | none needed |
| Detector: attempts it overlaps | 90% (105 of 117) | not computed | 62% for the same detections placed at random | none needed |
| Arm position reader, under chin vs over jaw (ROC-AUC, 84 attempts) | 0.72 | 0.57 to 0.84 | 0.50 guessing (200 shuffled-label runs: mean 0.50, p = 0.005) | hand-given |
| Arm position reader, agreement (kappa) | 0.37 | not computed | bar 0.40 | hand-given |
| Arm position reader inside the pipeline (ROC-AUC, 68 attempts) | 0.69 | 0.54 to 0.84 | 0.50 guessing | detector |
| Arm position reader inside the pipeline, plain accuracy | 63% | not computed | 69% always saying "under chin" | detector |
| Opponent-flattened reader, fighter crop (ROC-AUC, 114 attempts) | 0.73 | 0.60 to 0.85 | 0.50 guessing | hand-given |
| Opponent-flattened reader, agreement (kappa) | 0.34 | not computed | bar 0.40 | hand-given |
| Leg-control reader, body triangle, own hips-and-legs crop (ROC-AUC, 88 attempts) | 0.42 | 0.29 to 0.57 | 0.50 guessing | hand-given |
| Grip reader, figure-four, neck crop (ROC-AUC, 80 attempts) | 0.44 | 0.28 to 0.62 | 0.50 guessing | hand-given |

## What holds
- The detector finds back attacks well above chance.
- The arm position reader ranks attempts above chance when told where the attempt starts.
- The opponent-flattened reader does about as well (same recipe, untuned, one of three tries). Caveat: on the same 88
  attempts the whole frame scores nearly as well as the fighter crop (0.78 vs 0.81), so it may partly read the camera
  shot rather than the posture. On the clean new-fight test below it came close to the agreement bar but did not pass it.

## What doesn't
- The detector flags 41% of footage (7% is inside an attempt); only 32% of its detections touch an attempt; 0.58 false
  positives per minute; it does not find the start.
- The arm position reader's yes/no calls are weak: below the 0.40 agreement bar, and from the detector's start they are worse
  than always saying the common answer.
- Adding 5 attempts moved the reader from 0.75 / kappa 0.44 (79 attempts) to 0.72 / 0.37 (84). It is that fragile.
- On the demo clip (picked by a rule fixed beforehand) the reader mostly says "not sure".
- Grip, legs and defender's hands are not readable. Legs had a fair test on their own crop (2026-12-07) and stayed at
  chance, as did grip; both are parked.

Sources: `reports/arm_reader.md`, `reports/arm_pipeline.md`, `reports/auto_demo.md`, `reports/clip_details_try.md`,
`research/attempt_clf/detector_v2.py`. The arm-reader setup was chosen after a first result on these attempts; the clean
new-fight test is below (`phase3_labels/NEW_TEST_FIGHTS.md`). One person's labels, finish-enriched sample.

Setup and training fights frozen in commit `31b0e2b`, before the new-fight labels.

## Clean new-fight test (scored once, 2026-12-08, [report](newfight_test.md))
Frozen models, bars fixed before any score was seen, 3 new fights the models never saw, 6 RNC attempts (5 over the
jaw, 1 under the chin), 59 minutes of footage. **Very few attempts:** one call more or less changes a score a lot.

| Part (frozen version) | Score | 95% range | Bar | Result |
|---|---|---|---|---|
| Choke-on light (2026-12-08): attempts caught | 6 of 6 (100%) | not computed | ≥ 50% | passed |
| Choke-on light: false positives per minute | 0.73 | not computed | ≤ 1.0 | passed |
| Choke-on light: per second (ROC-AUC) | 0.96 | 0.94 to 0.96 | none | |
| Arm position reader (2026-12-02), kappa | −0.29 | not computed | ≥ 0.40 | not passed |
| Arm position reader, ROC-AUC | 0.00 | 0.00 to 0.00 | none | the single under-chin attempt scored lowest |
| Opponent-flattened reader (2026-12-08), kappa | 0.33 | not computed | ≥ 0.40 | not passed |
| Opponent-flattened reader, ROC-AUC | 0.67 | 0.00 to 1.00 | none | |

- The light's counting (a run of 2 lit grid seconds, i.e. a 1-s span) differs from the detector's 2-s span, so its
  numbers are not comparable with the detector rows above.
- Flattened reader: the whole frame scored the same ROC-AUC (0.67), so it may read the camera shot.
- Arm position reader: its new-fight scores sat at 0.31–0.54, near the 0.5 cut-off. Many real attempts sit between
  under the chin and over the jaw, so mid-range scores are not necessarily wrong (owner, 2026-12-09). With 1 under-chin
  attempt the test can't tell bad luck from a real weakness.
- Dated retrains with these 6 attempts added (2026-12-09) are research only; only the frozen versions have this clean
  score ([retrain](retrain_2026_12_09.md), decision 2026-12-09).

## Owner's viewing notes (2026-12-02, one scored video, `tools/mvp/score_demo.py`)
- Looks good; better than expected. It is OK at back attacks.
- It gets confused when the fighters break apart but stay close.
- Labels only start right before a choke attempt, so back control without a choke counts as a "false alarm" here. Some
  of those alerts may be right about the back attack. Not measured; back-control-start labels (key K) would show how many.

## Would more data help? (`reports/learning_curve.md`)
- Detector: 0.78, 0.78, 0.79, 0.79 with 25/50/75/100% of the fights. Nearly flat: more of the same footage is unlikely to
  help much; the method needs to change. This also means the earlier rise from 0.75 (40 fights) to 0.79 (58 fights)
  should not be read as "more data did it" (the mix of footage changed too; not tested).
- Arm position reader: 0.65, 0.69, 0.72, 0.72. It rose, then levelled off; the runs overlap and the data is small, so a modest
  gain from more labels is neither shown nor ruled out.
