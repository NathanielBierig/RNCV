# Rerun of finish models v0.7c and v0.8 on the newer labels (issue #6, 2026-12-07)

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

Code: [`research/model/rerun_v07c_v08.py`](../research/model/rerun_v07c_v08.py), run as
`python research/model/rerun_v07c_v08.py <snapshot>` with the snapshot `git show f2ff138:phase3_labels/labels.csv` (the labels when v0.8 was chosen, 2026-10-27/28). It reuses the v0.8 recipe from `run_v07_coach.py` and the helpers in `refit_v08_all.py`, and edits neither. Starting point: [refit_v08_all.md](refit_v08_all.md).

**Terms.**
- **Brier score:** the average squared gap between the forecast and what happened. 0 is perfect, 0.25 is a coin flip, lower is better.
- **Leave-one-fight-out:** each fight is predicted by a model that never saw it.
- **95% range:** from resampling whole fights 4,000 times.
- **Source:** how an attempt was found.
  - *Finish-list* rounds were picked because they ended in a finish.
  - *Candidate* rounds were picked for failed attempts.
- **Source-only baseline:** a forecast that knows nothing but the source. It uses the finish rate of the attempt's source, from the other fights. The one row with a blank source counts as "not finish-list", as in `refit_v08_source_check.py`.

## Rules fixed before running

These come from DECISIONS 2026-12-03 and the owner's choices on 2026-12-07.

- **Score that decides:** Brier at the 2-s mark, read on the attempts labeled after v0.8 was chosen ("newer").
  - **v0.7c replaces v0.8 only if** it is lower there **and** the 95% range of the difference excludes zero.
- **Extra scores, shown but never deciding:**
  - Brier over every second;
  - Brier **2 s before the outcome** (owner's request: the position 2 s before the tap, stoppage or escape);
  - log loss, calibration slope and ranking (AUC).
- **Deep lock:** both models use keep = **50%** (owner, 2026-12-03). v0.8 is also scored at 25% and 100%. Another value replaces 50% only by the same test. 70% is shown for information (the owner's idea), not as a candidate.

## Bottom line

- 🟢 **v0.8 stays.** On the 45 newer attempts, v0.7c is not better: +0.004 worse at 2 s, 95% range −0.002 to +0.009.
- 🟢 **The deep lock stays at 50%.** No value clearly wins at 2 s on the newer attempts. The differences are in the thousandths.
- 🔴 **Neither model beats the source-only baseline.** On the newer attempts v0.8 is clearly worse than it (0.170 vs 0.085). The 116-attempt score (0.216 vs 0.251 for the plain average) looks like a gain, but it is mostly the sampling mix, not reading positions.
  - This is the same finding as `refit_v08_all.md`, not a new or stronger one.
  - This report scores the **published coding**, which has no source term, so it sits well above the baseline (0.216 vs 0.162).
  - The refit report's source-aware v0.8 scored 0.175 on the same 116 attempts and still did not beat the baseline (+0.013, range −0.021 to +0.044).
- 🟢 **Unclear details are rare:**
  - grip 9%;
  - arm position 3%;
  - two-on-one blank in 1 attempt;
  - every other detail 0%.

## Update 2026-12-08: v0.8 with body triangle at no effect

On 2026-12-08 the owner set body triangle to no effect in v0.8 (`LEAN_DROP` in `run_v07_coach.py`; DECISIONS 2026-12-08). The reason is cause and effect: a body triangle can't lower the attacker's chance. The same script was rerun with the same rules on the committed recipe (f683fea), where the dropped factors (body triangle, both hooks, chin tucked, attacker fatigue) are locked at exactly ×1.00. That run matched the earlier run with prior sd 0.05 at three decimals. The harness check still rebuilds the 10-28 recipe exactly. v0.7c is unaffected. The sections below keep the 2026-12-07 numbers (body triangle free) as the record. **Use these for box 6.**

| | All 116, Brier @2 s | Every second | 2 s before outcome | Newer 45, @2 s |
|---|---|---|---|---|
| v0.8, body triangle free (12-07) | 0.216 | 0.201 | 0.182 | 0.170 |
| **v0.8, body triangle at no effect (12-08)** | **0.217** | **0.202** | 0.182 | **0.173** |
| v0.7c | 0.220 | 0.204 | 0.185 | 0.174 |
| Plain average | 0.251 | 0.251 | — | 0.227 |
| Source-only baseline | 0.162 | 0.162 | — | 0.085 |

- 🟢 **The rule's verdict is unchanged: v0.8 stays.** On the newer attempts, v0.7c minus the new v0.8 is **+0.001 (−0.008 to +0.007)**. v0.7c is not lower, and the range includes zero.
- 🟢 **The deep lock stays at 50%.** On the newer attempts at 2 s, compared with 50%:
  - 25%: −0.0005 (−0.0011 to +0.0003);
  - 100%: +0.0004 (−0.0008 to +0.0014).

  Neither range excludes zero.
- 🟡 **The change costs a little forecast accuracy:** +0.003 at 2 s on the newer attempts, +0.001 on all 116. That's within noise. It was made for a reason, not to fit the data.
- 🔴 **Still no gain beyond how rounds were picked.** On the newer attempts, v0.8 minus the source-only baseline is +0.088 (+0.017 to +0.154).
- 🟡 **For the record:** the v0.8 recipe changed after the 2026-12-07 results were seen. The rule's verdict is the same under both recipes, so the change doesn't affect the choice.
- Unchanged:
  - harness check (0.245 vs 0.249);
  - frozen hold-out (v0.7c minus v0.8 +0.007, −0.000 to +0.012);
  - the attempt counts;
  - the unclear rates.

## Box 1. Nothing held back is touched; usable count

- 🟢 **The new-fight test clips** (`phase3_labels/NEW_TEST_FIGHTS.md`) are **not in `labels.csv`**. Checked by fighter pair:
  - Dvalishvili v O'Malley;
  - Orolbai v Musayev;
  - Almeida v Lewis;
  - Costa v Durden.

  The only other Lewis row is Cormier v Lewis, a different fight.
- 🟢 **PREREG A9** (no interim look at H1–H3 before labeling closes). This report shows **forecast scores and unclear rates only**:
  - no fitted effect size (odds multiplier) for any detail;
  - no labels-only Firth fit (a small-sample logistic regression, the study's own test method).

  It does not run or open `prereg_analysis.py`. The study's test set is "every attempt labeled when labeling closes", so no attempts are set aside; the rule is about not looking early.
- 🟡 **For the record:** `refit_v08_all.md` §3 (2026-12-06) printed per-detail effect sizes, including labels-only ones, the day before A9 was written. This rerun adds none.
- 🟢 **Usable attempts: 116 of 119 rows, from 60 fights, 50 finishes.** Dropped:
  - Blachowicz v Pereira R1 (bell);
  - Teixeira v Santos R2 (bell);
  - Chimaev v Whittaker R1 (not a rear-naked choke).
- 🟢 **Snapshot when v0.8 was chosen:** 73 rows, **71 usable**, 42 fights. All 71 were found in today's file:
  - One by its end time: Pantoja v Asakura R2, whose start was moved today (19.81 → 17.8 s). It counts as old.
  - 7 other old rows changed only `seconds_to_lock`, which the model doesn't read.
- 🟢 **Newer attempts: 45**, all from 18 fights added since, with 10 finishes (22%).
  - Sources: 34 candidate, 10 finish-list, 1 blank.
  - This is not the "17 new fights / 41 attempts" set in `refit_v08_all.md`, which used the 2026-11-01 snapshot.

## Harness check

The 2026-10-28 comparison was rerun on the old snapshot with the deep lock at 25%, as published:

| | Brier @2 s |
|---|---|
| v0.8 as chosen 10-28 | **0.245** |
| v0.7c | **0.249** |
| Difference (95% range) | −0.004 (−0.008 to +0.000) |

This matches MODEL_SPEC §4g exactly, so the setup is sound.

## Box 2. Scores

Leave-one-fight-out on all 116 attempts. The "newer" rows are the same predictions, kept only for the 45 newer attempts. Deep lock at 50% for both models.

| | Attempts | Brier @2 s | Every second | 2 s before outcome | Log loss | Slope | AUC |
|---|---|---|---|---|---|---|---|
| **All 116:** plain average | 116 | 0.251 | 0.251 | — | 0.696 | — | — |
| **All 116:** source-only baseline | 116 | **0.162** | 0.162 | — | 0.493 | — | 0.65 |
| **All 116:** v0.8 | 116 | 0.216 | 0.201 | 0.182 | 0.623 | 0.73 | 0.69 |
| **All 116:** v0.7c | 116 | 0.220 | 0.204 | 0.185 | 0.633 | 0.68 | 0.68 |
| **Newer 45:** plain average | 45 | 0.227 | 0.227 | — | 0.646 | — | — |
| **Newer 45:** source-only baseline | 45 | **0.085** | 0.085 | — | 0.323 | — | 0.77 |
| **Newer 45:** v0.8 | 45 | 0.170 | 0.169 | 0.151 | 0.520 | 0.96 | 0.77 |
| **Newer 45:** v0.7c | 45 | 0.174 | 0.171 | 0.151 | 0.531 | 0.93 | 0.78 |

How to read the columns:
- **Slope** is the calibration slope: 1.0 means the forecasts are spread just right.
- **AUC** asks whether the model ranks finishes above non-finishes: 0.5 is chance, 1.0 is perfect.

Differences, with 95% ranges:

| Comparison | Set | @2 s (decides) | Every second | 2 s before outcome |
|---|---|---|---|---|
| **v0.7c minus v0.8** | all 116 | +0.004 (−0.000 to +0.008) | +0.004 (−0.000 to +0.008) | +0.003 (−0.001 to +0.008) |
| **v0.7c minus v0.8** | **newer 45** | **+0.004 (−0.002 to +0.009)** | +0.002 (−0.004 to +0.007) | −0.000 (−0.007 to +0.007) |
| v0.8 minus plain average | all 116 | −0.036 (−0.071 to +0.001) | −0.051 (−0.083 to −0.019) | −0.070 (−0.104 to −0.036) |
| v0.8 minus plain average | newer 45 | −0.057 (−0.103 to −0.003) | −0.058 (−0.101 to −0.006) | −0.076 (−0.123 to −0.017) |
| **v0.8 minus source-only baseline** | all 116 | +0.053 (−0.001 to +0.107) | +0.038 (−0.013 to +0.088) | +0.019 (−0.032 to +0.069) |
| **v0.8 minus source-only baseline** | newer 45 | **+0.085 (+0.013 to +0.151)** | +0.084 (+0.013 to +0.148) | +0.066 (−0.007 to +0.133) |

Notes on the newer attempts:
- **The plain average is not a fair baseline there.** It comes from all 116 attempts (about 43% finish), while the newer attempts finish 22%. So v0.8's −0.057 against it is mostly the lower finish rate, not position reading.
- **v0.8 over-predicts in the middle:**

| Predicted | Attempts | Observed |
|---|---|---|
| 39% | 13 | 15% |
| 55% | 7 | 29% |

  Same direction as `refit_v08_all.md` §5.
- **Within finish-list rows** (same source), ranking is weak:
  - all 116: AUC 0.64;
  - newer: AUC 0.50, but that is only 10 rows, too few to mean anything.
- **The "2 s before the outcome" score is easier.** The coder sees the end before coding the last position change, so that position may carry a little hindsight. It is shown, not used to decide.

A secondary view, fit only on the 71 old attempts and scored on the 45 newer ones: v0.8 0.204, v0.7c 0.211, difference +0.007 (−0.000 to +0.012). Same verdict.

## Box 3. Verdict under the fixed rule

🟢 **v0.8 stays as the model.** On the newer attempts, v0.7c's Brier at 2 s is *higher* (worse) than v0.8's: +0.004, range −0.002 to +0.009.

The rule needed v0.7c to be lower with a range below zero. It is neither. The result is the same with the deep lock at 25%.

🔴 **Not a claim that v0.8 reads positions well.** Both versions lose to the source-only baseline on the newer attempts. The gap between v0.7c and v0.8 (hooks, chin tucked and attacker fatigue shrunk to no effect) is a few thousandths, far smaller than the gap to that baseline.

## Box 4. Deep lock (v0.8, two-on-one keeps 25%, 50%, 100%)

| Keep | All 116 @2 s | Newer @2 s | Newer, minus 50% (95% range) | Newer, 2 s before outcome, minus 50% |
|---|---|---|---|---|
| 25% | 0.216 | 0.169 | −0.0006 (−0.0012 to +0.0002) | −0.0011 (−0.0027 to +0.0001) |
| **50%** | 0.216 | 0.170 | — | — |
| 100% | 0.216 | 0.171 | +0.0006 (−0.0006 to +0.0015) | +0.0028 (+0.0006 to +0.0064) |
| 70% (info only) | 0.216 | 0.170 | +0.0003 (−0.0002 to +0.0007) | +0.0010 (+0.0002 to +0.0024) |

**How many attempts does this touch?** The rule only changes an attempt when a two-on-one happens inside a deep lock (arm under the chin, grip locked, hand hidden):

| | At the 2-s mark | At any point in the attempt |
|---|---|---|
| All 116 | **7** (6 fully deep) | 15 |
| Newer 45 | **0** | 5 |

So on the newer attempts, the setting can't change any 2-s forecast directly. It only shifts them a hair by changing what the model learns from the other fights.

- 🟢 **50% stays.** At 2 s, no value's range excludes zero.
- 🟡 **Extra score only:** 2 s before the outcome (where the 5 newer attempts come in), 100% and 70% score a little worse than 50%, and 25% is level with it (its range touches zero). 70% does not win and is not a candidate under the rule.
- 🟡 **The size of all this is tiny:** thousandths of a Brier point, because so few attempts reach this position. 50% is the owner's judgment, and the labels don't contradict it.

## Box 5. How often each detail was unclear

Counted at the 2-s mark (the state the model reads) and 2 s before the outcome. "Unclear" means the coder marked it unclear. "Blank" means no value was entered. The model counts both as halfway.

| Detail | Unclear @2 s, all 116 | Blank @2 s, all 116 | Unclear @2 s, newer 45 | Unclear 2 s before outcome, all 116 |
|---|---|---|---|---|
| Grip | **10 (8.6%)** | 0 | 4 (8.9%) | 6 (5.2%) |
| Arm position | 3 (2.6%) | 0 | 2 (4.4%) | 3 (2.6%) |
| Two-on-one | 0 | 1 (0.9%) | 0 (1 blank, 2.2%) | 0 (1 blank) |
| Legs | 0 | 0 | 0 | 0 |
| Hand hidden | 0 | 0 | 0 | 0 |
| Flattened | 0 | 0 | 0 | 0 |
| Chin tucked | 0 | 0 | 0 | 0 |

- 🟢 **Unclear labels don't explain the tie.** Chin tucked, one of the details v0.8 drops, is never unclear, and legs (hooks) never are either.
- 🟡 **Grip is the hardest detail to see** (about 1 in 11 attempts at 2 s). It gets clearer later in the attempt (5% at the end).

## Box 6 (not done here)

Note 2026-12-08: the owner named the resulting model **v0.8b** (DECISIONS 2026-12-08). The MODEL_SPEC top box and the README now show its 116-attempt score. The 50% deep lock in the code and the app re-export follow after #5.


⚪ The published numbers and the app's model were not touched. That work waits for #4. Nothing was changed in:
- `docs/MODEL_SPEC.md`
- the README
- `tools/`
- `labels.csv`
- PREREG or FACTORS

Since v0.8 stays, box 6 means:
- updating the MODEL_SPEC top box and the README row to the 116-attempt score with the 2026-12-08 recipe: 0.217 vs 0.251 at 2 s, 0.202 vs 0.251 over every second;
- adding "body triangle" to the top box's list of factors at no effect;
- showing the source-only baseline beside it: 0.162;
- removing the "rerun is planned" line;
- moving the app's deep lock from 25% to 50%. The code default is still `DEEP_TWO_ON_ONE_KEEP = 0.25`. This changes the scores by less than 0.001.
