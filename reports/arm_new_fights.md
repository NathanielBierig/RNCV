# Arm reader on fights it never saw (2026-12-08): too few attempts to judge

**Bottom line:** the frozen arm reader got **2 of 6** clean new-fight attempts right (ROC-AUC 0.50, kappa −0.50). That is no better than guessing, but 6 attempts from 3 fights cannot confirm or refute the cross-validated 0.72. All three over-the-jaw attempts read as "under the chin", so watch for a lean toward the common answer.

Scored once, at the owner's request (issue #22, step 1, arm-reader part). `research/attempt_clf/arm_reader.py` was imported unchanged (C=0.1, ViT-B-32 crop + mirrored crop, mean over 1 to 4 s, cut-off 0.5) and run with its own `--new` procedure. Test fights are those not in `arm_frozen_fights.txt` (41 fights). Training: 2769 crops from 35 fights; any fight by a test attacker was dropped from training. Nothing was retuned.

One difference from a plain `--new` run: the Poirier v Saint Denis crops carry a stale row key (round 2 on the crops, round 1 in `labels.csv`), so each crop was matched to every attempt whose 1 to 4 s window holds it. This is the same rule as in `reports/arm_reader_holdout.md`. Script: scratchpad `score8.py`, not committed.

## Result

| Fight | Attempt start (video s) | Hand label at 2 s | Crops in window | Reader score | Reader says |
|---|---|---|---|---|---|
| Costa v Durden | 494.58 | over jaw | 12 | 0.52 | under chin (wrong) |
| Oliveira v Chandler 2 | 1200.70 | over jaw | 12 | 0.52 | under chin (wrong) |
| Oliveira v Chandler 2 | 1545.26 | over jaw | 0 | not scored | none: no crops between 1 and 4 s |
| Poirier v Saint Denis | 366.70 | under chin | 11 | 0.45 | over jaw (wrong) |
| Poirier v Saint Denis | 367.62 | under chin | 10 | 0.43 | over jaw (wrong) |
| Poirier v Saint Denis | 378.17 | under chin | 8 | 0.67 | under chin (right) |
| Poirier v Saint Denis | 378.30 | under chin | 8 | 0.67 | under chin (right) |

| Measure | Result | Compare with |
|---|---|---|
| Attempts / fights | 6 / 3 (4 under the chin) | |
| Ranking score (ROC-AUC) | 0.50 | 0.50 guessing; 0.72 cross-validated |
| 95% range | not meaningful (3 fights to resample) | |
| Agreement (kappa) | −0.50 | 0 guessing; goal 0.40 |
| Correct at cut-off 0.5 | 2 of 6 | 4 of 6 by always saying "under the chin" |

Not in the table: Du Plessis v Till (844.41 s, over jaw) scored 0.64, "under chin", wrong, in the 2026-12-07 run. Its fight is in the training set, so it is not clean.

## How to read this

- The 4 Poirier attempts are about 2 events (366.70/367.62 s and 378.17/378.30 s overlap). In effect this is about 4 independent calls.
- The three over-the-jaw scores sit just above the cut-off (0.52, 0.52, 0.64). With 69% under the chin in training, the reader may lean toward that answer. Three cases cannot show it.
- These attempts have now been seen. They can't serve as a fresh test again; the next clean score needs new fights.

## What would make a real test (estimate)

About 30 new attempts with at least 10 over the jaw. Over-the-jaw attempts are the scarce side; the 26 attempts whose clips are lost are 25 under the chin, so they would not help much.

**Watch list: unlabeled fights by attackers who have gone over the jaw before** (from `labels.csv`; past habit, not a promise). Khabib v McGregor and Chimaev v Whittaker are already labeled and in the training set, so they can't be used.

| Fight | Round | Queue | Attacker's past over-jaw attempts |
|---|---|---|---|
| Khamzat Chimaev v Li Jingliang | 1 | findable #41 | 2 of 6 |
| Khamzat Chimaev v Rhys McKee | 1 | long #217 | 2 of 6 |
| Charles Oliveira v Jim Miller | 1 | findable #93 | 6 of 12 |
| Charles Oliveira v Christos Giagos | 2 | findable #245 | 6 of 12 |
| Charles Oliveira v Tony Ferguson | 1, 3 | long #212, #85 | 6 of 12 |
| Reinier de Ridder v Kevin Holland | 1 | findable #32 | 1 of 3 |
| Raul Rosas Jr. v Christian Rodriguez | 1 | long #80 | 2 of 2 |
| Brandon Moreno v Brandon Royval | 1 | long #203 | 2 of 3 |
| Alexandre Pantoja v Brandon Royval | 2 (2021), 4 (2023) | findable #211, long #50 | 1 of 2 |
| Aljamain Sterling v TJ Dillashaw | 1, 2 | long #53, #221 | 1 of 3 |
| Rafael Dos Anjos v Kamaru Usman | 2 | failures #47 | 1 of 1 |

Also open: 4 attempts marked "unclear" at 2 s (`phase3_labels/arm_unclear_queue.csv`), but those fights are in the training set, so they don't add to the clean test.
