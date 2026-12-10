# Pre-registered primary analysis

Primary model: n = 83 attempts, 45 finishes, 43 attackers.

| Term | Odds ratio | 95% profile CI | Cluster bootstrap 95% (by attacker) | Verdict (§8) |
|---|---|---|---|---|
| H1 arm under the chin | 3.91 | 1.46–11.44 | 1.35–18.38 | SUPPORTED |
| H2 strong legs | 0.64 | 0.24–1.64 | 0.22–1.47 | inconclusive |
| H3 defender two-on-one | 1.87 | 0.70–5.29 | 0.63–8.28 | inconclusive |
| round time left (per min) | 0.88 | 0.70–1.09 | 0.60–1.10 | adjustment |

Sensitivity (b) unclear = 0 (n = 85): H1 OR 4.36 [1.64, 12.75] SUPPORTED; H2 OR 0.65 [0.25, 1.66] inconclusive; H3 OR 1.69 [0.64, 4.67] inconclusive

Sensitivity (b) unclear = 1 (n = 85): H1 OR 3.28 [1.26, 9.20] SUPPORTED; H2 OR 0.72 [0.28, 1.78] inconclusive; H3 OR 1.43 [0.56, 3.77] inconclusive

Sensitivity (c) without cut_out (n = 82): H1 OR 4.42 [1.61, 13.38] SUPPORTED; H2 OR 0.54 [0.19, 1.43] inconclusive; H3 OR 2.23 [0.81, 6.68] inconclusive

## Dated correction (2026-12-10): duplicates removed and one label re-graded

The table above is the confirmatory run **as it was run** (2026-12-09, commit `d7b7b20`), and it stays the record. Two
problems were found afterwards, both **after the results had been seen**:

- **Six attempts were in the data twice.** The 2 random-subset fights with video (Figueiredo–Moreno R3, Maia–Askren R3)
  had already been labeled from the finish list, and were labeled again on 2026-12-09 from other video files (rows
  37–39 and 53–54 = rows 151–155). A Poirier–Saint Denis R1 attempt was also in twice (rows 74 and 78), although the
  2026-11-22 cleanup meant to drop it. PREREG §2 counts attempts "duplicates removed"; `prereg_analysis.py` did not.
  The owner chose to keep the random-subset copies, as the better-labeled ones, and drop the finish-list copies and
  row 78. Keeping the finish-list copies instead gives n = 77, H1 ×3.33 [1.20, 10.00], also supported.
- **Oliveira–Gamrot R2 was re-graded** by the owner on the replay review (commit `74adc90`): the attempt starts 6.6 s
  later, and at the 2-s mark it is a one-arm choke over the jaw (it was labeled arm under the chin + wrist grip), so it
  leaves the primary model.

Counts: 154 labeled RNC attempts → **148 unique** → 78 in the primary model (its own eligibility rules).

Primary model, corrected: n = 78 attempts, 42 finishes, 43 attackers.

| Term | Odds ratio | 95% profile CI | Cluster bootstrap 95% (by attacker) | Verdict (§8) |
|---|---|---|---|---|
| H1 arm under the chin | 3.51 | 1.29–10.37 | 1.23–18.11 | SUPPORTED |
| H2 strong legs | 0.68 | 0.25–1.77 | 0.22–1.52 | inconclusive |
| H3 defender two-on-one | 2.05 | 0.76–5.88 | 0.71–8.87 | inconclusive |
| round time left (per min) | 0.88 | 0.70–1.08 | 0.58–1.08 | adjustment |

Sensitivity (b) unclear = 0 (n = 80): H1 OR 3.96 [1.47, 11.69] SUPPORTED; H2 OR 0.69 [0.26, 1.79] inconclusive; H3 OR 1.82 [0.69, 5.11] inconclusive

Sensitivity (b) unclear = 1 (n = 80): H1 OR 2.95 [1.12, 8.36] SUPPORTED; H2 OR 0.76 [0.29, 1.92] inconclusive; H3 OR 1.57 [0.61, 4.19] inconclusive

Sensitivity (c) without cut_out (n = 77): H1 OR 3.95 [1.42, 12.08] SUPPORTED; H2 OR 0.57 [0.20, 1.53] inconclusive; H3 OR 2.44 [0.87, 7.42] inconclusive

H4 grip ladder, corrected (rows 75 onward, row 78 dropped): n = 50 new attempts, 18 finishes; one arm 0/15, palm-to-palm
/ gable / wrist pull 5/16, figure-four 13/19. H4 grip rank, per step ×6.38 [2.44, 22.41], **SUPPORTED**; arm under the
chin (held fixed) ×3.67 [0.89, 17.52].

- **Every verdict is the same.** H1 shrinks from ×3.91 to ×3.51 and stays supported; H4 from ×6.58 to ×6.38.
- Not re-run on the corrected data: the hazard model, sensitivity (d) and the A6 check below, and the exploratory
  sections. They are as run on 2026-12-09. The base rate is unaffected (it uses the random-subset copies, which are kept).

## Pre-specified analyses coded after the primary result was seen (2026-12-09)

These five pieces were in PREREG (§2, §7, A6, A7) but `prereg_analysis.py` never coded them. They were coded on 2026-12-09, after the primary result above had been seen, in `research/rnc_science/prereg_secondary.py`, which imports the primary script's own exclusions, codings, Firth fit and profile CI, so the exclusions are identical. The rules come from PREREG. Nothing was tuned and no factor was added. The script passed a self-test on simulated data (`prereg_secondary_selftest.txt`). It then printed sample sizes only, and ran once on the real labels (commit `d7b7b20`). Cross-check: the hazard sample minus its 2 bell rows equals the primary sample (83 attempts, 45 finishes).

**Readings where PREREG is not explicit (flagged; written into the script before the real run):**
- ⚑ **Hazard model:** two cause-specific discrete-time hazard models on the same person-second data. In the finish model an escape ends the time at risk; in the escape model a finish does. `escape` and `position_change` both count as escape, and bell is censored. Time at risk starts at 4 s (every eligible attempt is still going then, §4), in 1-s bins. H1–H3 and round time left are taken at their landmark values; A2's time-varying option is not used. A2 *allows* `state_changes` as time-varying covariates here; it does not require them. Of the 85 attempts, 35 change at least one H1–H3 factor after 2 s (arm 16, legs 16, two-on-one 19), so a version that follows the state second by second could differ. It was not run: it would be a second look after these results were seen, and is the owner's call. The baseline is one log-time term. The §8 rule is shown on the finish hazard as a label only; the confirmatory verdicts stay the primary model's.
- ⚑ **H4, "saved after 2026-11-01":** taken from git. `labels.csv` at commit `f0465f1` (2026-11-01, the last label commit that day) has exactly 75 rows, A7's "75 earlier attempts", and all 75 are current rows 0–74. Two Poirier–Saint Denis rows had their round corrected later, with the same video times. H4 uses rows 75 onward.
- ⚑ **H4 model:** `success ~ grip rank + arm under the chin`, nothing else. One arm stays in at rank 0, because A7 puts it on the ladder (§3 drops it only from the primary model). Unclear grips and unclear arm positions are left out, as are bell, attempts under 4 s, `excluded_` rows and the 1 non-RNC row. Short choke and gable never occur in the data.
- ⚑ **Base rate:** finishes ÷ all labeled RNC attempts in the random-subset fights (bell counts as no finish), with an exact (Clopper–Pearson) 95% interval. It ignores clustering within fights.
- ⚑ **Sensitivity (d):** the indicator is 1 for `finish_list` or `candidate_round` and 0 for `random_fight`.
- ⚑ **A6 check:** every row of the 13 labeled fights whose `fight_id` is in `labeling_queue_long.csv` is dropped (whole fights, whatever their `found_via`). Neither random-subset fight is in that file, so the base rate is the same either way. The A6 check of the primary model is a re-fit on that subset. The primary result above is unchanged.

**Caveats to read with the numbers:**
- **Base rate:** only 2 of the 9 eligible random-subset fights had usable video (Figueiredo–Moreno, Maia–Askren). The other 7 had none, and the tenth draw was a women's fight, out of scope under A1. Those 2 are exactly the 2 drawn fights that ended in an RNC finish, so each usable fight holds at least one finish by construction. Any rate from them is therefore pushed **upward**, and it would rest on 5 attempts in 2 fights, so the base rate is reported as not measurable (section 3 below; corrected 2026-12-10, owner).
- **H4:** the 16 one-arm attempts (rank 0) finished 0 times, which drives much of the per-step estimate. The A7 test does not separate one-arm chokes from the step from mid-grips to figure-four. The interval is wide, and the test is on 51 attempts, not the 75 A7 planned.
- **A6:** H1 is not robust to dropping the long-control fights: the primary model gives OR 2.96 with lower bound 0.95, inconclusive, with only 25 failures left (13 of 38 are gone). The direction and size barely change, so much of this is lost precision. In the same subset the hazard model's H1 still clears 1, at 2.29 [1.05, 5.52].

### 1. Secondary: discrete-time hazard model (§7)

Attempts 85 (45 finishes, 38 escapes, 2 bell = censored); 792 person-seconds at risk from 4 s.

| Term | Finish hazard OR per second [95% profile CI] | §8 rule on finish hazard (label only) | Escape hazard OR per second [95% profile CI] |
|---|---|---|---|
| H1 arm under the chin | 2.34 [1.11, 5.43] | CI excludes 1, predicted direction | 0.51 [0.25, 1.02] |
| H2 strong legs | 0.88 [0.46, 1.72] | inconclusive | 1.46 [0.72, 3.11] |
| H3 defender two-on-one | 1.47 [0.75, 2.86] | inconclusive | 0.67 [0.31, 1.36] |
| round time left (per min) | 0.85 [0.73, 1.03] | — | 0.96 [0.81, 1.18] |
| log seconds since start | 1.03 [0.63, 1.67] | — | 1.04 [0.60, 1.78] |

*A6 check, without the 13 long-control fights:*

Attempts 68 (43 finishes, 25 escapes, 0 bell = censored); 685 person-seconds at risk from 4 s.

| Term | Finish hazard OR per second [95% profile CI] | §8 rule on finish hazard (label only) | Escape hazard OR per second [95% profile CI] |
|---|---|---|---|
| H1 arm under the chin | 2.29 [1.05, 5.52] | CI excludes 1, predicted direction | 0.68 [0.30, 1.61] |
| H2 strong legs | 0.92 [0.47, 1.85] | inconclusive | 1.20 [0.50, 3.09] |
| H3 defender two-on-one | 1.33 [0.67, 2.58] | inconclusive | 0.69 [0.28, 1.59] |
| round time left (per min) | 0.78 [0.61, 1.01] | — | 1.43 [0.95, 2.26] |
| log seconds since start | 1.04 [0.63, 1.70] | — | 1.12 [0.58, 2.18] |

### 2. H4 grip ladder (A7), attempts saved after 2026-11-01 only

n = 51 new attempts, 18 finishes. Finishes / attempts by rank: 0 (one arm, short choke) 0/16; 1 (palm-to-palm, gable, wrist pull) 5/16; 2 (figure-four) 13/19.

| Term | Odds ratio [95% profile CI] | Verdict (§8) |
|---|---|---|
| H4 grip rank, per step | 6.58 [2.54, 22.92] | **SUPPORTED** |
| arm under the chin (held fixed) | 3.63 [0.88, 17.47] | adjustment |

*A6 check, without the 13 long-control fights:*

n = 31 new attempts, 16 finishes. Finishes / attempts by rank: 0 (one arm, short choke) 0/9; 1 (palm-to-palm, gable, wrist pull) 4/7; 2 (figure-four) 12/15.

| Term | Odds ratio [95% profile CI] | Verdict (§8) |
|---|---|---|
| H4 grip rank, per step | 10.11 [2.75, 88.32] | **SUPPORTED** |
| arm under the chin (held fixed) | 12.08 [1.48, 289.01] | adjustment |

### 3. Base finish rate from the random subset (§2)

**Not measurable.** Only 2 of the 9 eligible random-subset fights had usable video, and they are the only 2 drawn fights that ended in an RNC finish, so any rate from them runs high by construction (5 attempts in 2 fights). No rate is shown.

*A6 check, without the 13 long-control fights:* the same (neither random-subset fight is a long-control fight).

*Corrected 2026-12-10, owner: the base rate is reported as not measurable, with no rate shown. The script's printed rate is superseded.*

### 4. Sensitivity (d): primary model + selected-vs-random indicator (side check only)

n = 83 (5 from random fights): H1 OR 3.81 [1.43, 11.15] SUPPORTED; H2 OR 0.67 [0.25, 1.74] inconclusive; H3 OR 1.98 [0.73, 5.85] inconclusive; selected-vs-random OR 1.84 [0.27, 14.47].

*A6 check, without the 13 long-control fights:*

n = 68 (5 from random fights): H1 OR 2.83 [0.91, 9.38] inconclusive; H2 OR 0.73 [0.23, 2.20] inconclusive; H3 OR 1.99 [0.65, 6.77] inconclusive; selected-vs-random OR 2.73 [0.40, 22.57].

### 5. A6 check of the primary model (the primary result above is unchanged)

Without the 13 labeled fights listed in `labeling_queue_long.csv` (40 rows dropped): n = 68, 43 finishes: H1 OR 2.96 [0.95, 9.72] inconclusive; H2 OR 0.64 [0.21, 1.88] inconclusive; H3 OR 1.77 [0.60, 5.67] inconclusive

## Exploratory, decided after the results above: hazard model with the position followed every second (2026-12-09)

Owner decision, made after the landmark hazard results were seen; PREREG A2 allows `state_changes` in the hazard model. **Exploratory: no §8 verdict, and it can't confirm anything**, because these attempts' arm, legs and two-on-one effects had already been seen. Rules (T1–T5 in `research/rnc_science/hazard_every_second.py`) were written before the single run: same attempts, outcomes and model as the landmark hazard model; H1–H3 follow the logged changes with a **1-s lag** (a change counts only once it has been in place a full second), so the end of the choke can't leak the outcome; a change to `unclear` keeps the last value. The self-test (`hazard_every_second_selftest.txt`) recovers a known effect (true 3.00; with the lag 2.77, the 2-s state 1.62). The per-second Brier below is **not comparable** with the finish model's Brier in `docs/MODEL_SPEC.md` (different unit, sample and model).

792 person-seconds from 55 fights; in 326 of them the position differs from the 2-s state (after the 1-s lag).

| Term (current position, 1 s earlier) | Finish hazard OR per second [95% profile CI] | Escape hazard OR per second [95% profile CI] |
|---|---|---|
| H1 arm under the chin | 2.87 [1.28, 7.63] | 0.44 [0.23, 0.85] |
| H2 strong legs | 0.98 [0.47, 2.18] | 0.82 [0.37, 1.91] |
| H3 defender two-on-one | 1.07 [0.55, 2.07] | 1.02 [0.51, 2.03] |
| round time left (per min) | 0.84 [0.71, 1.02] | 0.99 [0.84, 1.22] |
| log seconds since start | 0.99 [0.60, 1.59] | 1.04 [0.59, 1.78] |

Out-of-fight Brier per second (792 seconds, 55 fights, each predicted by a model that never saw it; lower is better): every second **0.0552**, 2-s state **0.0554**, constant rate 0.0537. Every second minus 2-s: -0.0002 (95% range -0.0012 to +0.0010).

*A6 check, without the long-control fights:*

685 person-seconds from 46 fights; in 288 of them the position differs from the 2-s state (after the 1-s lag).

| Term (current position, 1 s earlier) | Finish hazard OR per second [95% profile CI] | Escape hazard OR per second [95% profile CI] |
|---|---|---|
| H1 arm under the chin | 2.66 [1.14, 7.52] | 0.63 [0.28, 1.46] |
| H2 strong legs | 0.82 [0.39, 1.86] | 0.90 [0.32, 3.06] |
| H3 defender two-on-one | 1.27 [0.65, 2.51] | 1.05 [0.47, 2.38] |
| round time left (per min) | 0.77 [0.60, 1.00] | 1.42 [0.96, 2.19] |
| log seconds since start | 0.97 [0.59, 1.56] | 1.13 [0.57, 2.20] |

Out-of-fight Brier per second (685 seconds, 46 fights, each predicted by a model that never saw it; lower is better): every second **0.0604**, 2-s state **0.0606**, constant rate 0.0590. Every second minus 2-s: -0.0002 (95% range -0.0026 to +0.0026).

## Exploratory: figure-four vs other two-hand grips (2026-12-09, owner question, after all results above)

Asked after the H4 result. **Exploratory only:** these attempts were already seen. The clean test is H6 in PREREG amendment A12, on new fights only, and it was written before these numbers were computed. Model: `success ~ figure_four + arm under the chin`, Firth with 95% profile CI. Exclusions are as in H4: one-arm chokes and unclear grip or arm are left out. Palm-to-palm, gable and wrist pull form one "other two-hand" group (gable never occurs).

| Attempts | Figure-four finished | Other two-hand finished | Figure-four OR [95% CI] | Arm under the chin OR [95% CI] |
|---|---|---|---|---|
| All labeled (n = 76) | 36/52 | 9/24 | 3.39 [1.22, 9.92] | 3.85 [1.41, 11.17] |
| Saved after 2026-11-01 (n = 35) | 13/19 | 5/16 | 3.77 [0.93, 16.99] | 3.77 [0.93, 16.99] |

The two identical intervals on the second line are a coincidence of a symmetric table, checked by cross-tab: swapping grip and arm gives the same counts.

## Exploratory: H5 and H6 on the fights first labeled on 2026-12-09 (not the A12 test)

Fights first labeled on 2026-12-09: 15 (31 labeled rows).

- **H5 (every-second arm):** 14 attempts, 7 finishes, 138 person-seconds. Arm under the chin (current, 1 s earlier) finish-hazard OR 5.15 [0.98, 34.92].
- **H6 (figure-four vs other two-hand grips):** n = 12: figure-four finished 7/8, other two-hand 1/4. Figure-four OR 3.89 [0.26, 87.97]; arm OR 6.60 [0.25, 1118.93].

These attempts were part of the data that suggested H5 and H6, so this is a subset check, not a clean test, and gets no §8 verdict. A12 itself can't run: labeling is closed.

## Exploratory: one-arm chokes at the landmark that later switched grip (2026-12-09, owner question)

Asked after the H4 result. **Descriptive counts only, on attempts already seen; no model and no §8 verdict.** All labeled RNC attempts whose grip at the 2-s landmark was one arm (rows tagged `excluded_` left out; bell counts as no finish; no other exclusion, so this is wider than the H4 sample). "Switched" means a two-hand grip (figure-four, palm-to-palm, gable or wrist pull) appears later in the logged grip sequence. Script: `research/rnc_science/one_arm_switch.py`.

| One arm at the landmark | Attempts | Finished |
|---|---|---|
| Later switched to a two-hand grip | 21 | 7 |
| Stayed one arm | 23 | 1 |
| All | 44 | 8 |

The H4 sample's 0/16 for one-arm chokes covers only the newer attempts, with H4's exclusions. Across all labeled attempts, one-arm starts that later got the second hand on finished more often than those that stayed one-armed.
