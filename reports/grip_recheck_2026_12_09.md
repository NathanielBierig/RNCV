# Grip recheck: does a separate figure-four weight help the finish model? (2026-12-09)

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

Code: [`research/model/grip_recheck.py`](../research/model/grip_recheck.py), run as `python research/model/grip_recheck.py <snapshot>`, with the snapshot from `git show f2ff138:phase3_labels/labels.csv` (as in [rerun_v07c_v08.md](rerun_v07c_v08.md)). It reuses that rerun's code and edits no model file. Nothing was committed; neither the default model nor `docs/MODEL_SPEC.md` was changed.

**Terms.**
- **Brier score:** the average squared gap between the forecast and what happened. 0 is perfect, 0.25 is a coin flip, lower is better.
- **Leave-one-fight-out:** each fight is predicted by a model that never saw it.
- **95% range:** from resampling whole fights 4,000 times.
- **Figure-four:** the choking hand grips the other arm's biceps. **Other two-hand grips:** palm-to-palm, gable or wrist pull.

## The question changed slightly

The ask was to *add* a figure-four vs other two-hand grip term to v0.8b. But **v0.8b already has one.** It has two separate grip weights:
- figure-four vs no lock;
- other two-hand grips vs no lock.

The gap between those two weights *is* the figure-four term. Adding a third weight would count the same thing twice.

So the fair test runs the other way: does keeping figure-four separate earn its place?
- **v0.8b** (as published): figure-four and other two-hand grips have their own weights.
- **One-weight model:** a single "two-hand lock" weight for all of them. The figure-four weight is locked at no effect, in the labels and in the scenario cards. Everything else is unchanged, including the deep-lock rule.

## This is exploratory

- The figure-four hint (odds ratio 3.39, [prereg_analysis.md](prereg_analysis.md)) came from **the same labels** used here.
- v0.8b's figure-four weight is fit on those same labels too.
- So this is a check of fit on data we've already seen, not a clean test. The clean test (H6 in PREREG A12) can't run, because labeling is closed.

## Rules (same as the rerun, set 2026-12-03)

- **Score that decides:** Brier at the 2-s mark, leave-one-fight-out on all usable attempts, read on the attempts labeled after v0.8 was chosen ("newer").
- **The simpler model replaces v0.8b only if** it scores lower there **and** the 95% range of the difference excludes zero. Otherwise v0.8b stays.
- **Extra scores, shown but never deciding:** Brier over every second, Brier 2 s before the outcome, log loss, calibration slope, AUC, and the source-only baseline.

## Bottom line

- 🟢 **v0.8b stays as it is. It's a tie.** On the 77 newer attempts, the one-weight model minus v0.8b is **+0.001 (−0.006 to +0.007)** at 2 s. Neither model is clearly better.
- 🟡 **Figure-four doesn't improve the forecasts.** It finishes more often than other two-hand grips in the labels (fitted ×3.8 vs ×2.4 against no lock). But splitting the two moves the forecasts by about a thousandth of a Brier point.
- 🟢 **Nothing to change.** v0.8b already keeps figure-four separate, so the hint is already in the live model.

## Data

- **Usable attempts:** 148 from 74 fights, 60 finishes. Labeling closed at 154 rows; the drops follow `refit_v08_all.usable`, the same as in the rerun.
- **Newer attempts:** 77 from 34 fights, 20 finishes. All 71 old attempts were found in today's file.
- **Grip at the 2-s mark:**
  - figure-four 61;
  - other two-hand 31;
  - no lock 43;
  - unclear or blank 13.
- ⚠️ **These numbers are not MODEL_SPEC's.** That top box is scored on 116 attempts. This run uses all 148, so v0.8b's scores here differ. MODEL_SPEC was left as it is.

## Harness check

This re-ran the 2026-10-28 comparison on the old snapshot, with the deep lock at 25%:
- v0.8 as chosen: **0.245**;
- v0.7c: **0.249**;
- difference: −0.004 (−0.008 to +0.000).

This matches the published numbers exactly, so the setup is sound.

## Scores

Leave-one-fight-out, deep lock 50%.

| | Attempts | Brier @2 s | Every second | 2 s before outcome | Log loss | Slope | AUC |
|---|---|---|---|---|---|---|---|
| **All 148:** plain average | 148 | 0.245 | 0.245 | — | 0.684 | — | — |
| **All 148:** source-only baseline | 148 | 0.191 | 0.191 | — | 0.565 | — | 0.57 |
| **All 148:** v0.8b (figure-four separate) | 148 | 0.200 | 0.190 | 0.174 | 0.588 | 0.83 | 0.72 |
| **All 148:** one two-hand-lock weight | 148 | 0.201 | 0.188 | 0.172 | 0.590 | 0.83 | 0.72 |
| **Newer 77:** plain average | 77 | 0.219 | 0.219 | — | 0.631 | — | — |
| **Newer 77:** source-only baseline | 77 | 0.172 | 0.172 | — | 0.525 | — | 0.53 |
| **Newer 77:** v0.8b (figure-four separate) | 77 | **0.158** | 0.161 | 0.147 | 0.490 | 1.02 | 0.78 |
| **Newer 77:** one two-hand-lock weight | 77 | **0.159** | 0.159 | 0.145 | 0.491 | 1.06 | 0.78 |

Differences, with 95% ranges:

| Comparison | Set | @2 s (decides) | Every second | 2 s before outcome |
|---|---|---|---|---|
| **One weight minus v0.8b** | **newer 77** | **+0.001 (−0.006 to +0.007)** | −0.002 (−0.009 to +0.004) | −0.002 (−0.011 to +0.005) |
| One weight minus v0.8b | all 148 | +0.000 (−0.005 to +0.005) | −0.002 (−0.007 to +0.003) | −0.002 (−0.008 to +0.004) |
| v0.8b minus source-only baseline | newer 77 | −0.014 (−0.084 to +0.051) | −0.011 (−0.078 to +0.049) | −0.025 (−0.090 to +0.035) |
| v0.8b minus source-only baseline | all 148 | +0.009 (−0.040 to +0.060) | −0.001 (−0.047 to +0.042) | −0.018 (−0.061 to +0.026) |
| v0.8b minus plain average | newer 77 | −0.061 (−0.099 to −0.022) | −0.058 (−0.093 to −0.021) | −0.072 (−0.110 to −0.032) |

- **The extra scores lean a hair toward the one-weight model** (−0.002 over every second and 2 s before the outcome). The ranges are wide on both sides, so this is noise, and these scores don't decide anyway.
- 🟡 **Side note, not part of this question:** with all 148 attempts, v0.8b now **ties** the source-only baseline (newer: −0.014, −0.084 to +0.051). On 116 attempts it was clearly worse than it (+0.085 on the newer 45). That's a move in the right direction, but still not a win.

## Fitted grip weights (information only)

Fit on all 148 attempts, as odds multipliers against no lock, with 80% ranges:

| Model | Figure-four | Other two-hand |
|---|---|---|
| v0.8b | ×3.83 (2.34–6.26) | ×2.38 (1.39–4.06) |
| One weight | (folded in) | ×3.29 (2.01–5.39) for any two-hand lock |

- **The two ranges in v0.8b overlap a lot.** The data lean toward figure-four but can't separate it clearly from the other grips.
- **The coach priors pull in the same order** (×2.6 vs ×1.9), so the labels and the coach agree on the direction.

## Owner's call

🔴 **No change is needed: v0.8b keeps its separate figure-four weight.** You could drop it for a simpler model, since the scores are a tie. But the rule set on 2026-12-03 keeps the current model in a tie, and the weight matches both the coach's view and the labels.
