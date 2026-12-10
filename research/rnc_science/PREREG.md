# Pre-registration: what makes a UFC rear-naked choke finish? (FROZEN v1.0)

> v1.0 (2026-10-19): v0.2 approved by the user and frozen, with one added exclusion rule (§3, atypical chokes). No pilot outcome had been tabulated.
>
> v0.2 (2026-10-18), from user review: hand-picked sampling with per-fighter caps (§2); bell excluded from the primary analysis (§3); the exploratory factor list expanded and multi-tag styles added (§6). Still a draft, so these changes are not amendments.

**Status: FROZEN v1.0** (approved by the user 2026-10-19). Committed *before* any pilot outcome is tabulated. The commit hash is cited in the write-up, proving the hypotheses came before the data. Later changes are allowed only as dated amendments at the bottom, never silent edits.

## 1. Question
Among UFC RNC attempts, which technical states at a fixed early moment are associated with the attempt finishing?

## 2. Data
- **Population:** UFC fights 2018–2026 with at least one RNC attempt. *(Amended A1, 2026-10-19: men's divisions only; see §9.)*
- **Sampling (hybrid; watching full fights at random is too slow):**
  - **Successes:** chosen from the 677-finish list (the finish time is known, so jump straight to it). Choosing by outcome keeps the factor comparisons (odds ratios) valid; it only distorts the *overall* finish %, which comes from the random subset below.
  - **Failures:** from rounds that UFC stats flag with submission attempts, and later from back-control moments flagged by the pose pre-labeler. No full-fight watching.
  - **Every** RNC attempt in a watched round is labeled, including failed attempts before a finish in the same round.
  - **Per-fighter cap:** at most 3 attempts per attacker and 3 per defender, so no single fighter (e.g. Charles Oliveira) dominates the results. *(Replaced by A3, 2026-10-21: max 5 attacking rounds (A4) and max 20 attempts per attacker; every attempt in a watched round is labeled; see §9.)*
  - **Random subset:** about 10 fights drawn at random (fixed seed, list fixed before watching) and fully labeled. This gives the honest base finish rate.
  - Each row records `found_via` (`finish_list`, `candidate_round`, `random_fight`). The analysis adjusts for it.
- **Unit:** one attempt, per [LABEL_SCHEMA.md](../../phase3_labels/LABEL_SCHEMA.md).
- **Target:** about 150 attempts, roughly balanced between successes and failures (balance from the hand-picked lists; the random subset is never trimmed).
- **Source:** live feed only (no replays), per [docs/FOOTAGE.md](../../docs/FOOTAGE.md).

## 3. Outcome
- `success` = tap, ref stoppage or unconscious.
- `escape` / `position_change` = failure.
- `bell` = **censored**: excluded from the primary logistic model, included as censored in the hazard model.
- **Atypical chokes** (e.g. one-armed or chin-linked chokes, as in Silva vs Delgado, Sep 2026) are tagged `rnc_style_at_L = one_arm`. They're **excluded from the primary model** but still counted and reported separately (count and finish rate).

## 4. Landmark and blinding
- Factors are coded at **L = 2 s after attempt start**. Eligible attempts are still ongoing at start + L + 2 s. Attempts that end sooner are reported separately (count and finish rate).
- **Blind coding:** the labeling tool pauses at start + L. Factors are coded there, *then* the clip plays on and the outcome is coded.
- No "deepest point", no "ever reached", no time-held predictor.

## 5. Hypotheses (confirmatory; primary model, at most 4 df)

| # | Factor (at L) | Coding | Prediction |
|---|---|---|---|
| H1 | `arm` | under_chin vs not | Higher odds of a finish |
| H2 | `lower_body` | body_triangle or two hooks vs less | Higher odds of a finish |
| H3 | `defender_two_on_one` | yes vs no | Lower odds of a finish |
| — | `round_time_left` | seconds at start | Adjustment only (bell censoring); no hypothesis |

## 6. Exploratory (labeled as such in every output)
`rnc_style_at_L` (key contrast: figure_four vs wrist_pull), `rnc_style_sequence` (descriptive), `upper_body` (added A2), `back_context`, `forearm_placement`, `choking_hand_tucked`, `second_hand_on_traps`, `squeeze_direction`, `chin_tucked`, `opponent_flattened`, round, weight class, `attacker_side` (sanity check: should be null). More may be added after the user's technique research, but only before v1.0 is frozen. Exploratory results are hints for a future study, never claims.

## 7. Analysis
- **Primary:** Firth logistic regression, profile-likelihood 95% CIs, reported as odds ratios.
- **Sensitivity checks:** (a) cluster bootstrap by attacker; (b) `unclear` coded as each extreme; (c) excluding attempts with `camera_cut_flag = cut_out`.
- **Secondary:** discrete-time hazard model (1-s bins; finish vs escape as competing outcomes; bell censored).
- **Reliability:** a second rater codes at least 30 attempts; Cohen's κ per factor. A factor with κ < 0.4 is reported as "not reliably codable from broadcast", whatever its OR.

## 8. Decision rules (written before data)
- A hypothesis is **supported** if its 95% CI excludes OR = 1 in the predicted direction; **contradicted** if it excludes 1 in the opposite direction; otherwise **inconclusive**. Inconclusive is a valid result and is reported as such.
- No factor is added to the primary model after seeing outcomes.
- Power (two groups of about 75, alpha = 0.05): about 90% for a 25-point difference in finish rate, about 50% for 15 points, about 25% for 10 points. Small effects are expected to come out inconclusive.

## 9. Amendments

### A1 (2026-10-19): population restricted to men's divisions
- **Change:** §2 Population becomes "UFC **men's** fights 2018–2026 with at least one RNC attempt". Fights whose `weight_class` contains "Women's" are out of scope for every analysis (primary, exploratory and base rate).
- **Why:** the owner decided to study men's divisions only. Women's and men's RNC finishing may differ (body size, grip strength, division depth), and with about 150 attempts the study can't power a sex-by-factor comparison. Mixing them would add unexplained variation instead.
- **Timing:** made before any attempt was saved (`phase3_labels/labels.csv` did not exist yet) and before any pilot outcome was tabulated. No hypothesis, coding, model or decision rule changes.
- **Sampling consequences:**
  - The success and failure queues: women's rows are skipped at labeling time and recorded as `status = out_of_scope_womens` (not `unwatchable`). The per-fighter caps are unchanged.
  - `random_10.csv`: women's fights in the fixed draw are excluded and **not replaced**, so the draw stays exactly as fixed before watching. The base finish rate is computed from the remaining men's fights, and the write-up reports how many were excluded.
- **Limitation (stated in the write-up):** findings apply to men's UFC divisions only.

### A2 (2026-10-20): upper-body control variable and a timestamped change log
- **Change 1, new exploratory variable:** `upper_body` ∈ {`body_lock`, `seatbelt`, `none`}, the attacker's upper-body control. It is separate from `control` (leg control), so the primary factor `lower_body` (§5, H2) is **unchanged**. It is added to §6 as exploratory only.
- **Change 2, change log:** after the landmark, changes in `control`, `upper_body`, `choke_arm_position`, `defender_two_on_one`, `chin_tucked`, `opponent_flattened`, `back_context` and `rnc_style` are recorded with their time since attempt start (`state_changes`, LABEL_SCHEMA.md).
- **Use rule:** `state_changes` and any post-landmark value are **descriptive, or time-varying covariates in the secondary discrete-time hazard model (§7) only. Never primary-model predictors.** This restates §4: longer attempts have more time to change state and more time to end in a finish, so post-landmark states would leak the outcome into the primary model.
- **Why:** labeling showed that attempts evolve, e.g. a body lock is added mid-attempt. Recording this makes the hazard model's "current state" bins possible and gives the write-up a descriptive picture of how chokes develop.
- **Timing:** made before any attempt was saved (`phase3_labels/labels.csv` had 0 rows). No hypothesis, primary coding, model or decision rule changes.
- **A2 addendum (2026-10-20, same day, owner request):** the change log also covers `forearm_placement`, `choking_hand_tucked`, `second_hand_on_traps` and `squeeze_direction` (all existing exploratory landmark fields). Same use rule: descriptive / secondary hazard model only.

### A3 (2026-10-21): per-fighter cap counts rounds, not attempts
- **Change:** the §2 per-fighter cap "at most 3 attempts per attacker and 3 per defender" is replaced by: **at most 3 rounds in which a fighter is the attacker, and at most 20 attempts per attacker in total. *(Raised to 5 rounds by A4, 2026-10-22.)*** No cap on defenders. Within a watched round, **every** RNC attempt is still labeled.
- **Why:** the old cap clashed with "label every attempt in a watched round" (e.g. Blachowicz 5 attempts, Oliveira 4 in one round). Capping attempts would throw labeling time away. The goal is unchanged: no single fighter's style dominates the results. Repeated attackers are also handled statistically (cluster bootstrap by attacker, §7).
- **Timing:** made with 16 attempts labeled, **before any outcome was tabulated or any factor model was fitted**. No hypothesis, coding, model or decision rule changes. Attempts already labeled all satisfy the new cap.
- Can be amended again (dated) if the cap turns out to bind too often.

### A4 (2026-10-22): attacking-round cap raised from 3 to 5
- **Change:** the A3 cap becomes **at most 5 rounds in which a fighter is the attacker** (the 20-attempt cap per attacker is unchanged; still no cap on defenders).
- **Why:** owner decision. Prolific back-takers (e.g. Charles Oliveira, already 4 labeled rounds) are a real part of UFC RNC data; 5 rounds still stops any one fighter from dominating, and attacker clustering is handled in the analysis (§7).
- **Timing:** made with 36 attempts labeled, **before any outcome was tabulated or any factor model was fitted**. No hypothesis, coding, model or decision rule changes. The Oliveira–Gamrot round, excluded under A3, is restored.

### A5 (2026-11-01): exploratory factor for damage going into the choke
- **Change:** new exploratory field `defender_hurt_before` (FACTORS.md), plus exploratory use of public round-by-round strike stats. Neither enters the primary model.
- **Why:** owner decision. Damage before the choke is a plausible driver of finishes that the code book did not cover.
- **Timing:** made with 75 attempts labeled, **after outcomes were tabulated and after a first look at strike stats** (`reports/damage.md`). So anything found here stays exploratory; testing it would need a further amendment made before looking at new data. Attempts already labeled stay blank. No hypothesis, coding, model or decision rule changes.

### A6 (2026-11-01): long-control rounds added for computer-vision training
- **Change:** extra rounds with 3:00+ of control and a submission attempt (`phase3_labels/labeling_queue_long.csv`), chosen for long sequences, not at random. Their attempts carry `found_via = candidate_round`; every analysis also reports results without the fights in that file.
- **Why:** owner decision; the main focus is now the computer reading positions on its own, which needs long varied sequences.
- **Timing:** made with 75 attempts labeled. No hypothesis, coding, model or decision rule changes.

### A7 (2026-11-01): H4, grip ladder, tested on new attempts only
- **Change:** new hypothesis H4: grip at the landmark ranks figure-four (2) > palm-to-palm, gable, wrist pull (1) > one arm, short choke (0), and each step raises the odds of a finish. Test: Firth logistic with the rank as one number and arm position held fixed, 95% profile interval, using the §8 decision rule. Unclear grips are left out.
- **Data:** only attempts saved after 2026-11-01. The 75 earlier attempts are excluded from the test, because the pilot grip rates were seen before H4 was written. H4 runs in its own model, since the primary model is already at its 4 df limit.
- **Why:** owner decision; coaching ranks grips and no study has measured it.
- **Target:** 75 new attempts. Simulated power: about 75% at ×2.1 per step, 32% at ×1.5. H1–H3 are unchanged.

### A8 (2026-11-01): reliability in two checks
- **Change:** §7 asked for a second rater on at least 30 attempts. It becomes: the main coder re-codes 20–30 attempts weeks later, blind to the first labels, and a second person codes about 15 of the same attempts. The κ < 0.4 rule applies to the second-rater check.
- **Why:** owner decision; a second rater is hard to find on a $0 solo project.
- **Cost, stated in the write-up:** this is a weaker check than planned. Self-agreement shows consistency only, and κ on about 15 attempts is imprecise.

### A9 (2026-12-07): confirmatory sample lowered from about 150 to about 120 labeled attempts
- **Change:** the §2 target ("about 150 attempts") becomes **about 120 labeled attempts** (counted as in §2: every labeled attempt, pilot attempts included, duplicates removed). Labeling closes after the planned final session (the new-fight clips in `phase3_labels/NEW_TEST_FIGHTS.md`), a stopping point set by footage and time, not by results. The confirmatory analysis of H1–H3 (§5, §7) is then run **once, on every attempt labeled when labeling closes**. **No interim looks and no early stopping:** no confirmatory or hypothesis-outcome analysis is run before labeling closes, and nothing labeled later is added to this test. The "about 75 per group" power line in §8 is superseded by the simulation in [POWER_NOTE.md](POWER_NOTE.md) (update 2026-12-07).
- **Unchanged:** H1, H2, H3 and H4 (A7), their codings, the primary model, the sensitivity and secondary analyses (§7), and the §8 decision rules (supported / contradicted / inconclusive; inconclusive is a valid result). **H4 still counts only attempts saved after 2026-11-01**; the 75 earlier attempts stay excluded from it.
- **Why:** about 120 labeled attempts is all that is reachable with the footage and time left. Stopping at a number we can actually reach is better than leaving the test open.
- **Consequence for power (simulated, same assumptions as the 2026-10-29 note, no new ones):** 120 labeled attempts is roughly 72 eligible ones, because only about 60% enter the primary model (POWER_NOTE.md). At that size (about 120 labeled) the chance that H1 (arm under the chin) comes out *supported* is **27%** if the labels-only effect is the true one, **58%** under the coaches' expectation and **73%** under the pilot-model estimate. So **the arm-under-chin test will likely be inconclusive**, and H2 and H3 even more so (H2 0–20%, H3 8–57%). Reporting "inconclusive" is then the expected outcome, not a failure. H4 is affected too: with about 120 in total, only about 40–50 attempts are new (an estimate from the labeled count, not simulated), well below the 75 planned in A7, so H4 is also likely to be inconclusive.
- **Timing and blindness:** made without running or opening any confirmatory or hypothesis-outcome analysis and without consulting current effect estimates for H1–H4. The only numbers used are the already-published pilot-based scenarios in POWER_NOTE.md and a synthetic-data simulation. No hypothesis, coding, model or decision rule changes.

### A10 (2026-12-09): confirmatory sample back to about 150 labeled attempts
- **Change:** the target returns to **about 150 labeled attempts** (counted as in §2: every labeled attempt, pilot attempts included, duplicates removed), reversing A9's lowering to about 120. Labeling closes at about 150, or earlier if footage or time runs out; the confirmatory analysis then runs once on what was labeled, and the report says which happened.
- **Unchanged:** H1, H2, H3 and H4 (A7), their codings, the primary model, the sensitivity and secondary analyses (§7), and the §8 decision rules. H4 still counts only attempts saved after 2026-11-01.
- **Why:** more footage looks reachable than A9 assumed, and A9's own simulation shows low power at about 120 (27% chance that H1 comes out *supported* if the labels-only effect is the true one).
- **Timing and blindness:** made at 127 labeled rows, before any confirmatory or hypothesis-outcome analysis of H1–H4 was run or opened, and without consulting current effect estimates for H1–H4. No hypothesis, coding, model or decision rule changes.

### A11 (2026-12-09): reliability check dropped
- **Change:** the reliability check in §7, as reduced by A8 (the main coder re-codes 20–30 attempts blind to the first labels, and a second person codes about 15 of the same attempts), is **dropped**. Neither part is run. Every factor is coded by one person.
- **Consequence, stated in the write-up:** the κ < 0.4 rule (§7) can't be applied, so no factor can be reported as "not reliably codable from broadcast". All results rest on a single coder whose consistency is unmeasured. Agreement scores between the computer's readers and the hand labels compare a model with this one coder; they are not inter-rater reliability.
- **Why:** owner decision (confirmed 2026-12-09). A solo project not aimed at journal publication, with no second rater available, and the check would take a lot of labeling time.
- **Unchanged:** H1, H2, H3 and H4 (A7), their codings, the primary model, the sensitivity and secondary analyses (§7, apart from the reliability check), the §8 decision rules and the A10 target.
- **Timing and blindness:** made at 127 labeled rows, before any confirmatory or hypothesis-outcome analysis of H1–H4 was run or opened, and without consulting current effect estimates for H1–H4. No hypothesis, coding, model or decision rule changes.

### A12 (2026-12-09): two follow-up hypotheses for new fights only
- **Change:** two new hypotheses, tested **only on attempts saved after labels commit `d7b7b20`** (labels.csv had 155 rows then). Every attempt in that commit is excluded from both tests, because related results on those attempts were already seen.
  - **H5, current arm position:** in the discrete-time hazard model with the position followed every second, an arm under the chin (as it stood 1 s earlier) **raises the per-second chance of a finish**. Rules T1–T3 of `research/rnc_science/hazard_every_second.py` apply as written on 2026-12-09: same exclusions as the primary, bell censored, 1-s bins from 4 s, a 1-s lag, and a change to `unclear` keeps the last value. Test: the finish-hazard odds ratio for the arm, Firth, 95% profile interval, §8 rule.
  - **H6, figure-four vs other two-hand grips:** at the landmark, figure-four **raises the odds of a finish** compared with palm-to-palm, gable or wrist pull, with arm position held fixed. Test: Firth logistic `success ~ figure_four + arm under the chin`, 95% profile interval, §8 rule. One-arm and short chokes are left out (they are not two-hand grips), as are unclear grips or arm. Other exclusions are as in H4 (A7).
- **When:** run once, when the owner closes the next labeling batch. No interim looks. The report states how many new attempts there were. With a small batch, both are likely to come out inconclusive. That is a valid result.
- **Why:** owner decision. The exploratory every-second hazard model (2026-12-09) and the H4 counts suggested both effects, but on attempts already seen. New fights give them a clean test.
- **Timing:** made after the confirmatory, secondary and exploratory results of 2026-12-09 were seen. Since the tests use only attempts labeled after this amendment, none of their data has been seen. H1–H4, their codings and the §8 rule are unchanged.

### A13 (2026-12-10): commit IDs changed by a history clean-up
- **What:** the repository history was cleaned up. File contents, authors, dates and subject lines are unchanged. Every commit ID on `main` changed.
- **The freeze commit is kept:** the original v1.0 freeze commit `b8d817d` is unchanged and reachable under the tag `prereg-freeze` (its rewritten copy on `main` is `bdea1e4`). GitHub's activity record shows it arrived on 2026-10-18 at 21:25 UTC.
- **Nothing else changes:** no hypothesis, coding, model or decision rule.
- **Older IDs** written in earlier amendments, reports and code comments map to the new ones as follows:

| Before | After |
|---|---|
| `631c8ff` | `3aa1b33` |
| `31b0e2b` | `010f45e` |
| `2374308` | `52842ee` |
| `8d8ee7f` | `8c37338` |
| `62af7c8` | `74a72d3` |
| `af79470` | `2a585f2` |
| `d7b7b20` | `7b4ce7f` |
| `d23da22` | `099a5d3` |
| `77687d6` | `d647452` |
| `e63e44e` | `8163b96` |
| `f2ff138` | `d263c0f` |
| `74adc90` | `62d57cd` |
| `f0465f1` | `97a95f1` |
| `96b3e08` | `9548178` |
| `f683fea` | `da1d135` |
| `f5e28fc` | `1107324` |
| `7f2d9d9` | `f9bf85c` |
| `09b797a` | `cf09550` |
