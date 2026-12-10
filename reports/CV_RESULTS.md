# Computer vision: results by stage (2026-12-02, detail readers added 2026-12-07, clean new-fight tests 2026-12-08 and 2026-12-10)

| Stage | Score | 95% range | Compare with | Start time |
|---|---|---|---|---|
| Back-attack detector, per frame (ROC-AUC, 58 fights, one fight held out) | 0.79 | 0.75 to 0.84 ([how](detector_range.md)) | 0.50 guessing | none needed |
| Detector: attempts it overlaps | 90% (105 of 117) | 83% to 95% | 62% for the same detections placed at random | none needed |
| Arm position reader, under chin vs over jaw (ROC-AUC, 84 attempts) | 0.72 | 0.57 to 0.84 | 0.50 guessing (200 shuffled-label runs: mean 0.50, p = 0.005) | hand-given |
| Arm position reader, agreement (kappa) | 0.37 | not computed | bar 0.40 | hand-given |
| Arm position reader inside the pipeline (ROC-AUC, 68 attempts) | 0.69 | 0.54 to 0.84 | 0.50 guessing | detector |
| Arm position reader inside the pipeline, plain accuracy | 63% | 51% to 75% | 69% always saying "under chin" | detector |
| Opponent-flattened reader, fighter crop (ROC-AUC, 114 attempts) | 0.73 | 0.60 to 0.85 | 0.50 guessing | hand-given |
| Opponent-flattened reader, agreement (kappa) | 0.34 | not computed | bar 0.40 | hand-given |
| Leg-control reader, body triangle, own hips-and-legs crop (ROC-AUC, 88 attempts) | 0.42 | 0.29 to 0.57 | 0.50 guessing | hand-given |
| Grip reader, figure-four, neck crop (ROC-AUC, 80 attempts) | 0.44 | 0.28 to 0.62 | 0.50 guessing | hand-given |

How the ranges were filled in (2026-12-10): shares of attempts use an exact binomial range (it ignores that attempts in one fight are alike); kappa and false positives per minute resample whole fights 2,000 times, from each test's own saved scores recomputed on the labels as they were at the test (commit `631c8ff`). The two cross-validated kappas in the first table (0.37, 0.34) are still not computed.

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
| Choke-on light (2026-12-08): attempts caught | 6 of 6 (100%) | 54% to 100% | ≥ 50% | passed |
| Choke-on light: false positives per minute | 0.73 | 0.51 to 0.84 | ≤ 1.0 | passed |
| Choke-on light: per second (ROC-AUC) | 0.96 | 0.94 to 0.96 | none | |
| Arm position reader (2026-12-02), kappa | −0.29 | −0.36 to 0.00 | ≥ 0.40 | not passed |
| Arm position reader, ROC-AUC | 0.00 | 0.00 to 0.00 | none | the single under-chin attempt scored lowest |
| Opponent-flattened reader (2026-12-08), kappa | 0.33 | 0.00 to 0.55 | ≥ 0.40 | not passed |
| Opponent-flattened reader, ROC-AUC | 0.67 | 0.00 to 1.00 | none | |

- The light's counting (a run of 2 lit grid seconds, i.e. a 1-s span) differs from the detector's 2-s span, so its
  numbers are not comparable with the detector rows above.
- Flattened reader: the whole frame scored the same ROC-AUC (0.67), so it may read the camera shot.
- Arm position reader: its new-fight scores sat at 0.31–0.54, near the 0.5 cut-off. Many real attempts sit between
  under the chin and over the jaw, so mid-range scores are not necessarily wrong (owner, 2026-12-09). With 1 under-chin
  attempt the test can't tell bad luck from a real weakness.
- Dated retrains with these 6 attempts added (2026-12-09) are research only; only the frozen versions have this clean
  score ([retrain](retrain_2026_12_09.md), decision 2026-12-09).

## Second clean new-fight test (scored once, 2026-12-10, [report](newfight_test2.md))
Same frozen versions and bars as the first test. 12 fights first labeled 2026-12-09 that no frozen part trained on
([list](../phase3_labels/NEW_TEST_FIGHTS_2.md)), 25 RNC attempts (arm: 11 over the jaw, 11 under the chin, 3 unclear).
The choke-on light is scored only on the 6 fights whose attacker was not in its training (owner, 2026-12-10): 7
attempts, 74 minutes of no-choke footage.

| Part (frozen version) | Score | 95% range | Bar | Result |
|---|---|---|---|---|
| Choke-on light (2026-12-08): attempts caught | 3 of 7 (43%) | 10% to 82% | ≥ 50% | **not passed** |
| Choke-on light: false positives per minute | 0.70 | 0.40 to 1.12 | ≤ 1.0 | passed |
| Choke-on light: per second (ROC-AUC) | 0.83 | 0.71 to 0.92 | none | |
| Arm position reader (2026-12-02), kappa (19 attempts, 9 fights) | −0.19 | −0.59 to 0.05 | ≥ 0.40 | not passed |
| Arm position reader, ROC-AUC | 0.43 | 0.00 to 0.70 | none | |
| Opponent-flattened reader (2026-12-08), kappa (23 attempts, 11 fights) | 0.35 | 0.10 to 0.69 | ≥ 0.40 | not passed |
| Opponent-flattened reader, ROC-AUC | 0.79 | 0.67 to 0.96 | none | |

- **No part passed.** The light still separates choke seconds from other seconds (0.83), but at its frozen cutoff it
  lit up for only 3 of the 7 new attempts.
- Flattened reader: the whole frame scored as well (ROC-AUC 0.80, kappa 0.42), so by the rule fixed beforehand it may
  read the camera shot rather than the posture.
- From the detector's start (detector found 23 of 25 attempts): arm reader ROC-AUC 0.24, flattened reader 0.59, both not passed.
- 6 of the 25 attempts have no arm score: 3 have an unclear arm label, 1 (Sterling–Dillashaw, 618 s) has no neck crop
  in seconds 1–4, and the 2 Oliveira–Chandler 2 attempts are rows tagged `excluded_cap_A4`, which the readers' loaders
  skip (the flattened reader scores 23 for the same reason).

## Both clean tests together (descriptive, not a new pass/fail)
The two tests' own verdicts above stay as they are. This pools their attempts to show the total so far: 15 new fights,
each part's own scores recomputed exactly as in each test (same frozen versions, same training fights per test).

| Part | Both tests | 95% range (resampling whole fights) |
|---|---|---|
| Choke-on light: attempts caught | **9 of 13 (69%)**, 11 fights | 39% to 91% |
| Choke-on light: false positives per minute | 0.71 over 133 minutes | 0.52 to 0.94 |
| Choke-on light: per second (ROC-AUC) | 0.91 | 0.83 to 0.95 |
| Arm position reader, ROC-AUC (25 attempts, 12 fights) | 0.51 (chance) | 0.13 to 0.73 |
| Arm position reader, kappa | −0.07 | −0.48 to 0.27 |
| Opponent-flattened reader, ROC-AUC (29 attempts, 14 fights) | 0.74 | 0.57 to 0.92 |
| Opponent-flattened reader, kappa | 0.32 | 0.09 to 0.64 |
| Flattened recipe on the whole frame (camera check), ROC-AUC | 0.77 | 0.62 to 0.94 |

- Read: the light finds most choke seconds but misses some attempts; the arm reader is at chance on new fights; the
  flattened reader ranks above chance, about as well as the whole frame does.
- The first test's whole-frame check recomputes to 0.78 today (its report says 0.67): the whole-frame features of some
  training fights were re-extracted after 2026-12-08. The light, arm and flattened numbers reproduce both reports exactly.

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
