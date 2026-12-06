# Refit of model v0.8 on every usable attempt (2026-12-06)

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

Same recipe as v0.8 (`explore_v08.py` / `calibrate_v08.py`: v0.7 cards, coach priors, hooks and chin shrunk to no effect, scored leave-one-fight-out = each fight predicted by a model that never saw it). Nothing was changed in `labels.csv`, PREREG or the model files. Code: `research/model/refit_v08_all.py` (main), `refit_v08_source_check.py` and `refit_v08_source_check2.py` (the sampling-source check in §4: scores, and multipliers, labels-only and hold-out with a source term). The old snapshot is `git show 96b3e08:phase3_labels/labels.csv`.

**Bottom line.** 🟡 Refit on 116 attempts, v0.8 scores Brier 0.216 vs 0.251 for always guessing the average, better than before (0.244 vs 0.256). The multipliers hardly move. But most of that gain comes from the **sampling design** (finish-list rounds finish 66%, candidate rounds 5%), not from reading positions: against a baseline that only knows which source an attempt came from, v0.8 is no better (§4). The labels alone still cannot show any detail clearly helping once the source is accounted for.

## 1. Why attempts were dropped, and how many are usable now

Only three filters exist, in `state_model.load()`: a note containing `excluded_`, `sub_type` other than `rnc`, and `outcome = bell`. I found no other hidden drop (no unreadable rows, no zero-length attempts). Blank or "unclear" fields are **kept** and count as halfway.

| Snapshot | Rows in file | Usable | Fights | Finishes | Dropped |
|---|---|---|---|---|---|
| 2026-10-28 (v0.8 chosen) | 73 | 71 | 42 | n/a | 1 bell, 1 other_choke |
| 2026-11-01 (calibration check) | 75 | 73 | 43 | 40 (55%) | same two |
| **Now** | **119** | **116** | **60** | **50 (43%)** | the same two + 1 new bell |

The three dropped rows:
- 🟢 Blachowicz v Pereira R1: **bell**. The round ended mid-choke, so there is no outcome (censored: neither a finish nor a failure).
- 🟢 Teixeira v Santos R2: **bell** (new since the check).
- 🟢 Chimaev v Whittaker R1: **other_choke**, not a rear-naked choke.

Corrections to the premise: the dropped count was 2, not 3, in the 73-attempt run (your "71 of 74" matches the older 10-28 file, 71 of 73). And it is **1.6 times** as many attempts now (116 vs 73), not twice. Fights went 43 → 60.

🟡 **The mix changed more than the size.** The new fights are mostly *candidate rounds* (found by other means, picked for failed attempts): 30 of the 41 new-fight attempts. Finish-list attempts finish 48/73 (66%); candidate-round attempts finish 2/43 (5%). Overall finish rate fell from 55% to 43%, and within the 17 brand-new fights it is 24% (10/41).

## 2. Refit on all 116 vs v0.8 as published (73)

| | v0.8 on 73 (reproduced) | Refit on 116 |
|---|---|---|
| Brier at the 2-s mark, model | 0.244 | **0.216** |
| Brier, always the average | 0.256 | 0.251 |
| Difference (95% CI) | −0.012 (−0.054 to +0.037) | −0.036 (−0.071 to +0.000) |
| Brier over every second, model vs average | 0.223 vs 0.256 | **0.200 vs 0.251** |
| Difference (95% CI) | −0.033 (−0.069 to +0.006) | −0.051 (−0.083 to −0.020) |
| Calibration slope (1.0 = perfect) | 0.52 (published 0.55) | 0.73 |
| ROC-AUC (can it rank finishes above non-finishes) | 0.63 | 0.69 |

My reproduction matches the published figures (0.244, 0.256, 0.223, and the same multipliers to two decimals), so the harness is sound. Brier: 0 is perfect, 0.25 is a coin flip.

On its face this is the first time v0.8 clearly beats the average (over every second the interval excludes 0, at 2 s it just touches 0), and its numbers are less over-spread (slope 0.73). **Read §4 before believing it.**

Calibration, refit on 116 (predicted → observed): 0–30%: 20 → 33% (n=42); 30–50%: 39 → 27% (n=30); 50–70%: 58 → 52% (n=23); 70–100%: 79 → 76% (n=21). The middle bin now over-predicts, the low bin under-predicts.

## 3. Clutch multipliers

Your four numbers (arm 4x, figure-four 2.6x, other grips 1.9x, fatigue 0.6x) are the **coach priors**, not fitted results. What v0.8 actually fitted on 73 was 4.62 / 3.17 / 2.08 / 0.57. Odds multiplier, 80% range for the model columns, 95% for labels-only.

| Detail | Coach prior | v0.8 fit, 73 | **Refit, 116** | Labels only, 66 | **Labels only, 102** |
|---|---|---|---|---|---|
| Arm under chin (vs over jaw) | 4.0 | 4.62 (2.45–8.70) | **4.54 (2.62–7.85)** | 1.95 (0.49–8.28) | **2.89 (1.07–8.52)** |
| Figure-four (vs one arm) | 2.6 | 3.17 (1.84–5.48) | **3.57 (2.14–5.96)** | 2.19 (0.54–9.56) | **3.79 (1.17–13.31)** |
| Other grips (vs one arm) | 1.9 | 2.08 (1.11–3.89) | **2.31 (1.32–4.04)** | 2.55 (0.52–13.69) | **1.93 (0.58–6.56)** |
| Attacker fatigue (full) | 0.6 | 0.57 (0.25–1.28) | **0.62 (0.28–1.35)** | not in this view | not in this view |
| Two-on-one | 0.40 | 0.58 (0.34–0.98) | 0.62 (0.39–1.01) | 0.60 (0.15–2.19) | 1.10 (0.41–2.97) |
| Body triangle | 1.6 | 1.03 (0.63–1.70) | 0.77 (0.49–1.20) | 0.27 (0.06–1.12) | 0.37 (0.12–1.12) |
| Hand hidden | 1.25 | 2.07 (1.16–3.70) | 2.57 (1.52–4.34) | 3.90 (0.72–26.6) | 2.22 (0.62–8.56) |
| Flattened | 2.5 | 2.32 (1.35–3.97) | 1.92 (1.21–3.06) | 2.22 (0.74–7.21) | 1.80 (0.74–4.55) |

- 🟢 **The four multipliers you named barely move** in the model (4.6 → 4.5, 3.2 → 3.6, 2.1 → 2.3, 0.57 → 0.62). Fatigue's interval still includes 1.
- 🟡 **Labels-only view:** it was not "every detail at 1.0"; the point estimates were already above 1 for most details. The old problem was that every 95% interval included 1.0. With 102 complete attempts, **two** now exclude 1.0: arm under the chin (1.07–8.52) and figure-four (1.17–13.31). That is two of eight comparisons with no multiple-comparison correction, and the lower ends are barely above 1. Exploratory.
- 🔴 **Body triangle keeps pointing the wrong way** (×0.27, now ×0.37, against a coach prior of 1.6). The interval still includes 1, but it has been below 1 at both sizes. The model fit sits at 0.77 because the prior pulls it up.
- Note: my labels-only "old" column (66 attempts) differs slightly from `labels_only.md` (67), because I kept rear-naked chokes only, as the model fit does; the published file also counted the Chimaev other_choke row.
- 🟡 Two-on-one flipped in the labels-only view (0.60 → 1.10), with a wide interval. The direction is not stable.
- The new 17 fights *alone* (35 complete attempts, 9 finishes) give wildly different, wide labels-only numbers (arm 0.74, figure-four 48). Too few finishes to mean anything.

## 4. The catch: how attempts were found

Finish-list attempts and candidate-round attempts are both **selected on the outcome**, in opposite directions, and the candidate share rose from 14% (10/73) to 37% (43/116). The published model gives every non-random row the same "sample" intercept, so it cannot tell the sources apart. I re-ran the comparison giving finish-list rows their own intercept and **scoring each held-out attempt with its own source flag** (`refit_v08_source_check.py`; a first version of this check forgot the per-row flag and wrongly showed the gain vanishing, which I caught and fixed). Brier, leave-one-fight-out, lower is better:

| | 73 attempts | 116 attempts |
|---|---|---|
| Always the plain average | 0.256 | 0.251 |
| **Baseline that knows the source** (held-out finish rate of that source) | **0.206** | **0.162** |
| v0.8, published coding (A) | 0.244 | 0.216 |
| v0.8, source-aware (B) | 0.231 | 0.175 |
| B minus plain average, 2 s (95% CI) | −0.025 (−0.064 to +0.019) | **−0.076 (−0.111 to −0.041)** |
| **B minus source baseline, 2 s** | +0.025 (−0.026 to +0.080) | **+0.013 (−0.021 to +0.044)** |
| B minus source baseline, every second | +0.008 (−0.037 to +0.056) | +0.004 (−0.027 to +0.032) |
| Calibration slope, A / B | 0.52 / 0.68 | 0.73 / 1.09 |
| ROC-AUC overall, A / B | 0.63 / 0.68 | 0.69 / 0.82 |
| ROC-AUC inside finish-list rows only (B) | 0.62 | 0.63 |

- 🟢 Telling the model the source **does** help a lot (0.216 → 0.175; slope 1.09, nearly perfect), and the multipliers are stable under it (arm 4.2, figure-four 3.7, other grips 2.2, fatigue 0.41, two-on-one 0.62, body triangle 1.17).
- 🔴 But the **source alone** explains almost all of it: the source-only baseline (0.162) scores as well as or better than v0.8 (0.175; difference +0.013, CI −0.021 to +0.044). Within finish-list rows, where the source is the same, ranking is weak (AUC 0.63, as 0.62 before). So there is **no measurable evidence yet that the positions add forecasting skill beyond how the attempts were picked.** With the 116 attempts the data is simply dominated by the sampling mix.
- 🟡 The source is known only at labeling time, so the baseline is not something the app can use. It is a yardstick for how much of the score is design. Neither 0.175 nor 0.162 says anything about real UFC odds: random-fight rounds are still unlabeled.
- 🟡 With a source indicator added, **no** labels-only interval excludes 1.0 (arm 1.73 (0.49–6.26), figure-four 2.28 (0.57–9.55), other grips 2.65 (0.64–11.80), body triangle 0.50 (0.12–1.99)). So the two details in §3 that exclude 1.0 do so only in the unadjusted view.
- Limitation of this check: the finish-list-only intercept leaves candidate rows on the cards' "real-world" scale, though candidate rounds are failure-picked, not real-world. A cleaner design needs random-fight rounds.

## 5. A real hold-out: frozen v0.8 on the 17 new fights

v0.8 fit only on the 73 old attempts, scored on the 41 attempts from fights it never saw (10 finishes):

- 🟢 **Ranking is good:** ROC-AUC 0.80 (only 10 finishes, so the interval is wide; not computed). Brier at 2 s 0.196 vs 0.277 for the old base rate, difference −0.081 (CI −0.140 to −0.013). Caveat: that baseline is unfair, since the new fights finish at 24%, not 55%.
- 🔴 **Level is wrong:** it predicted more finishes than happened in every bin (0–30%: predicted 17%, observed 0/12; 30–50%: 39% vs 18%; 50–70%: 57% vs 33%; 70–100%: 79% vs 56%). The shift (intercept −1.19) is the lower finish rate of the new fights, i.e. the source mix again, not a failure of the position effects.
- A source-aware scoring of the same hold-out (each attempt scored with its own source flag) gives Brier 0.154. A source baseline for it is not meaningful: the old data holds only 10 candidate attempts, none finished.

## 6. Honest reading

- 🟢 Data: 116 usable of 119 rows, 60 fights; drops are only bells (2) and a non-RNC choke (1).
- 🟡 Headline refit improves v0.8 (0.216 vs 0.251; over every second 0.200 vs 0.251) and calibration (slope 0.55 → 0.73).
- 🔴 **That improvement is explained by the sampling mix.** A baseline that knows only the source scores 0.162, v0.8 with the same knowledge 0.175 (no clear difference). Inside finish-list rows the model ranks weakly (AUC 0.63). So the positions show no measurable gain beyond the source yet.
- 🟢 Multipliers are stable and the directions match coaching, except body triangle (and, weakly, two-on-one).
- 🟡 Labels alone: two details exclude 1.0 unadjusted; none do once the source is accounted for.
- 🔴 Frozen v0.8 ranks the 17 new fights well (AUC 0.80, 10 finishes) but over-predicts finishes in every bin because those fights finish less often.
- ⚪ Not done: no model change applied (a source term, `selected` coding). v0.8, the demo and MODEL_SPEC are unchanged. Nothing committed; PREREG untouched.
