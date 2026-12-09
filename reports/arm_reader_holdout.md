# Arm reader hold-out test (2026-12-07): too few attempts to say anything

**Bottom line:** of the 35 labeled attempts that are not in the original 84, only **5** can be scored with the frozen arm reader. The other 30 have no neck crops, or no arm label at 2 s. Five attempts cannot confirm or refute the 0.72. No bootstrap range is given because it would be meaningless.

Nothing was retuned. `arm_reader.py` was imported unchanged (C=0.1, window 1 to 4 s, cut-off 0.5, mirrored crops). `labels.csv` was only read. Analysis script: scratchpad `holdout.py`, not committed.

## The 84, reproduced

The 84 are the attempts with neck crops and an arm label under `labels.csv` as of the freeze (commit `d23da22`, 119 rows). Re-running the frozen cross-validation on them gives exactly the published numbers: 84 attempts, 41 fights, 35 attackers, 58 under the chin, ROC-AUC 0.72 (95% 0.57 to 0.84), kappa 0.37.

One of the 84 was re-timed on 2026-12-07 (Pantoja v Asakura r2, second attempt, start 19.81 to 17.8 s, commit `77687d6`). Its crops still carry the old key, so the current file gives 83 matches. It is treated as one of the 84 here, not as new.

## Why the other 35 rows are not in the 84

| Reason | Attempts | Can the reader score them? |
|---|---|---|
| Clip deleted, never cropped (all from fights outside the 41) | 26 | No. The footage must be re-obtained and run through `tools/save_neck_crops.py` |
| No arm label at 2 s (Blachowicz v Pereira x2, Vera v Grant, Salkilld v Gamrot) | 4 | No. There is nothing to score against |
| Crops exist but the saved row key is stale (labels fixed after the crops were made): Poirier v Saint Denis x4 (round 2 on crops, round 1 in labels), Du Plessis v Till x1 (round 3 on crops, round 2 in labels) | 5 | **Yes.** I matched crops to attempts by time inside the attempt window (1 to 4 s after start), the same window the reader uses. The reader's settings are untouched |

Of the 26 with no crops, 25 are labeled "under the chin" and 1 "over the jaw". Some of those clips have older whole-pair features in `data/attempt_clf/clips_crop/`, but that is a different feature set, not the reader's neck crops, so it cannot stand in.

The four fights in `phase3_labels/NEW_TEST_FIGHTS.md` (the planned clean test) have no labels yet, so none of them is in these 35.

## Result on the 5 scoreable attempts

The model was trained on the 84 only (3438 crops). A second run also dropped training attempts by the same attacker or from the same fight; it changed nothing except one score (0.64 to 0.65).

| Group | Fight | Attacker in the 84? | Hand label | Reader score (cut-off 0.5) | Reader says |
|---|---|---|---|---|---|
| (a) new fight | Poirier v Saint Denis, 366.70 s | no | under chin | 0.43 | over jaw (wrong) |
| (a) new fight | Poirier v Saint Denis, 367.62 s | no | under chin | 0.41 | over jaw (wrong) |
| (a) new fight | Poirier v Saint Denis, 378.17 s | no | under chin | 0.63 | under chin (right) |
| (a) new fight | Poirier v Saint Denis, 378.30 s | no | under chin | 0.63 | under chin (right) |
| (b) fight in the 41 | Du Plessis v Till, 844.41 s | yes (Du Plessis) | over jaw | 0.64 | under chin (wrong) |

| Measure | (a) new fights | (b) old fights | Both |
|---|---|---|---|
| Attempts / fights | 4 / 1 | 1 / 1 | 5 / 2 |
| Attackers also in the 84 | 0 of 1 | 1 of 1 | 1 of 2 |
| ROC-AUC | not defined (one class) | not defined (one class) | 0.00, 4 positives vs 1 negative; descriptive only |
| Bootstrap 95% range | not computed | not computed | not computed: only 2 fights to resample |
| Kappa | 0.00 (all four labels are one class) | not defined | -0.36 |
| Correct at cut-off 0.5 | 2 of 4 | 0 of 1 | 2 of 5 |

Read this plainly: the 4 Poirier attempts are really about 2 independent events, because 366.70 and 367.62 s overlap and so do 378.17 and 378.30 s. Both fights are one fight each. This is noise, not evidence against the reader, and it is also no support for it.

## What this means

- 🟡 The 0.72 is still unchecked. The cross-validated score stays "somewhat optimistic" as `reports/arm_reader.md` already says.
- 🔴 A real test needs on the order of 30 or more new attempts from fights outside the 41 (rough estimate; even then the 95% range would likely be about ±0.15 to 0.2 wide).
- ⚪ Cheapest ways to get there: label the four `NEW_TEST_FIGHTS.md` fights, or re-download the 26 deleted clips (25 of those 26 are "under chin", so they add counts but little on the over-jaw side, which is what ROC-AUC needs).

## Caveats

- Row keys were re-matched by time window for 5 attempts. If you prefer, fix the stale keys in `labels.csv` or regenerate those two crop folders; I did neither.
- The 84 are a finish-enriched sample labeled by one person.
- Labels used for the 5 are the current `labels.csv` values at 2 s.
