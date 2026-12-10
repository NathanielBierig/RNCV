# What makes a UFC rear-naked choke finish? A pre-registered study, and whether a computer can read it from video

*Final report (issue #24), 2026-12-10. Labeling closed on 2026-12-09 at 154 labeled attempts, and the pre-registered test ran once that day ([results](../../reports/prereg_analysis.md)). Code, labels and figures are in this repository. No UFC footage is included or redistributed.*

> **In plain words.**
> - A rear-naked choke (RNC) is the UFC's most common submission. Coaches agree on what makes one work: the arm under the chin, a locked grip, the legs controlling the body, and winning the hand fight. Nobody had counted which of these actually decides the finish.
> - We wrote down four predictions and the exact test before labeling any fight, then hand-labeled every choke attempt in the chosen rounds, pausing the video 2 seconds in so the label couldn't be swayed by how it ended.
> - **Results of the pre-registered test** (154 attempts labeled, 148 once 6 attempts labeled twice are removed, 78 in the main test): **an arm under the chin goes with about three and a half times the odds of a finish**, and **a choke that stays one-armed almost never finishes**. Leg control and the defender's two-on-one gave no clear answer either way: too little data.
> - **Can a computer do it alone? Partly.** It finds back attacks well above chance, but it can't place the second a choke starts, and it can't yet read the arm, grip, legs or hand fight well enough to be useful. One simple "choke is on" light passed a first small test on new fights (6 of 6 attempts) but failed a second (3 of 7).

---

## Abstract

**Background.** The rear-naked choke is the most common submission in the UFC. Coaching names its key details, but no study has measured which of them separates finished chokes from escaped ones at the elite level.

**Method.** Four hypotheses were pre-registered: three before any labeling (H1 arm under the chin, H2 strong leg control, H3 the defender's two-on-one hand fight) and a fourth (H4, grip ladder) later, tested only on attempts labeled after it was written. Every attempt in the watched rounds of men's UFC fights (2018–2026) was coded at a fixed moment, 2 s after the attempt started, with a labeling tool that hides the outcome. The test is a Firth logistic regression with a decision rule fixed in advance. Labeling closed at 154 attempts. As run, 83 (45 finishes, 43 attackers) met the pre-registered rules for the main test and H4 used 51; a dated correction after the run removed 6 attempts labeled twice and re-graded one, leaving 148 unique attempts, 78 in the main test and 50 for H4.

**Results.** Odds multipliers with 95% intervals ([results](../../reports/prereg_analysis.md)):
- **H1, arm under the chin: supported**, ×3.51 [1.29, 10.37] after the correction (as run: ×3.91 [1.46, 11.44]). It held in the pre-registered checks (a)–(d) and in a second-by-second model (×2.34 [1.11, 5.43], as run).
- **H2, strong leg control: inconclusive**, ×0.68 [0.25, 1.77].
- **H3, defender's two-on-one: inconclusive**, ×2.05 [0.76, 5.88]. Like H2, it leans opposite to the prediction, without a clear result.
- **H4, grip ladder: supported**, ×6.38 per step [2.44, 22.41] after the correction (as run ×6.58 [2.54, 22.92]), mainly because one-arm chokes in that sample never finished (0 of 15).
- **Base finish rate: not measurable** (only 2 of 9 randomly drawn fights had video).
- Two hints, found in the same data and not tested: figure-four vs other two-hand grips (×3.39 [1.22, 9.92]) and the arm followed every second (×2.87 [1.28, 7.63]).

**Applied model and video.** A replay finish model that blends expert estimates with the labels beats always guessing the average (Brier score, lower is better: 0.208 at the 2-s mark and 0.195 following the position, vs 0.246). But it only ties a simple guess that knows one thing: whether the round was picked because it ends in a choke finish. A back-attack detector finds back attacks well above chance (frame ROC-AUC 0.79, 58 fights); detail readers are weak or at chance.

**Conclusion.** Of the details coaches name, two clearly go with finishing a UFC rear-naked choke: the arm under the chin, and getting the second hand on. Whether leg control or the defender's hand fight matter for a single attempt is still open. The study is small, one person coded every attempt, and the sample is rich in finishes, so these are first measurements, not final ones. A computer can't yet read these details reliably from broadcast video.

---

## 1. Introduction

The rear-naked choke is the most common way UFC fights end by submission. A study of every UFC choke finish from 1993 to 2020 counted 904 choke finishes, 49.1% of them rear-naked chokes (Stellpflug 2020). It is also the submission most often shown clearly on a broadcast: the attacker is on the defender's back, the arm is across the neck, and the hands are often visible.

**How a blood choke works.** A rear-naked choke doesn't work by cutting off air. Two carotid arteries run up the sides of the neck and carry most of the brain's blood. The attacker's biceps presses one side and the forearm the other, with the crook of the elbow under the chin, so the windpipe sits in the gap. Blood flow to the brain drops, and the defender either taps or loses consciousness. Once the squeeze is released, blood returns and a fighter usually wakes within seconds.

That is why the details are thought to matter. An arm under the chin reaches the arteries, while a forearm across the jawbone rests on bone and shields them. A locked grip lets the attacker hold the squeeze with both arms. Leg control (two hooks, or a body triangle: legs locked around the defender's waist) keeps the defender from turning in to escape. And the defender's main counter is the **two-on-one**: both hands on the choking arm, peeling it off.

**What is already known.** Stellpflug et al. (2020) timed 81 MMA choke-outs: from a fully locked choke to unconsciousness took 9.0 s on average (95% CI 8.3–9.9 s; RNC 8.9 s), with no difference between choke types. People wake 4–8 s after release (Nimura et al. 2022). The only per-attempt finish rate found for UFC RNCs is 41% (a single unverified source, UFC 2007 to about 2013). **No study has measured whether the arm position, grip, legs or hand fight predict the finish** ([evidence review](../../research/priors_evidence/EVIDENCE.md), Q2).

**Two questions:**
1. *Among UFC rear-naked choke attempts, which technical states at a fixed early moment are associated with the attempt finishing?* This is the pre-registered study (§2–6).
2. *How much of that can a computer read on its own from broadcast video: the attempt, the details, the odds?* This is exploratory engineering, tested on fights left out of training (§7–8).

An honest "inconclusive" or "not yet" counts as a result. The study is small, and it says so throughout.

## 2. Pre-registration: deciding the test before seeing the data

With many possible details and a small sample, *something* will always look important by chance. To guard against that, the hypotheses, the coding, the model and the decision rule were written down and frozen as [PREREG.md](../../research/rnc_science/PREREG.md) v1.0 on 2026-10-19 (commit `b8d817d`, kept under the tag `prereg-freeze`), before the first label was committed (2026-10-20).

### 2.1 Hypotheses

| # | Detail at the 2-s landmark | Prediction |
|---|---|---|
| H1 | Choking arm under the chin (vs not) | More finishes |
| H2 | Body triangle or both hooks (vs less) | More finishes |
| H3 | Defender's two-on-one | Fewer finishes |
| — | Time left in the round | Adjustment only (accounts for the bell) |
| H4 (A7) | Grip ladder: figure-four (2) > palm-to-palm, gable, wrist pull (1) > one arm, short choke (0) | Each step up, more finishes |

H4 was added on 2026-11-01, after the pilot's grip rates had been seen. It is therefore tested only on attempts saved after that date, in its own model, with the arm position held fixed (A7).

**Decision rule, fixed in advance (PREREG §8).** A hypothesis is *supported* if its 95% interval excludes "no effect" (an odds multiplier of ×1) in the predicted direction, *contradicted* if it excludes it in the opposite direction, and *inconclusive* otherwise. Inconclusive is a valid result. No factor is added to the primary model after seeing outcomes.

### 2.2 Amendments

Every change after the freeze is a dated amendment at the bottom of PREREG.md, never a silent edit:

| Amendment | Date | What changed | Made before or after outcomes were seen |
|---|---|---|---|
| A1 | 2026-10-19 | Men's divisions only | Before any attempt was saved |
| A2 | 2026-10-20 | Exploratory upper-body field and a timestamped log of position changes (descriptive and secondary model only) | Before any attempt was saved |
| A3 | 2026-10-21 | Per-fighter cap counts rounds (3 attacking rounds, 20 attempts), not attempts | 16 attempts labeled, before any outcome was tabulated |
| A4 | 2026-10-22 | Attacking-round cap raised from 3 to 5 | 36 attempts labeled, before any outcome was tabulated |
| A5 | 2026-11-01 | Exploratory field for damage going into the choke | After: stays exploratory |
| A6 | 2026-11-01 | Long-control rounds added for computer training; every analysis also reported without them | 75 labeled; no test changed |
| A7 | 2026-11-01 | H4 grip ladder, new attempts only | After the pilot grip rates, hence the new-attempts rule |
| A8 | 2026-11-01 | Reliability check in two parts (self re-code and a smaller second-rater set) | No test changed |
| A9 | 2026-12-07 | Target lowered from about 150 to about 120 labeled attempts | Without opening any H1–H4 analysis or current estimate |
| A10 | 2026-12-09 | Target back to about 150 (reverses A9) | At 127 labeled rows, same blindness |
| A11 | 2026-12-09 | Reliability check (§7 / A8) dropped | At 127 labeled rows, same blindness; see §4.5 |
| A12 | 2026-12-09 | H5 (arm followed every second) and H6 (figure-four vs other two-hand grips), for new fights only | After all results were seen, hence the new-fights rule; no new fights were labeled (§6.1) |

**When pilot estimates were first seen.** On 2026-10-23, the day after A4, a first replay demo (MVP 0.1, commit `8c37338`) fitted and displayed odds multipliers for the arm, legs and two-on-one on 34 attempts. No hypothesis, coding or rule changed afterwards because of it, and the amendments made later (A5 onwards) state that outcomes had been seen. It is recorded here so the timeline is complete ([model spec](../MODEL_SPEC.md) §8).

**Blindness until the test.** A9 and A10 fix that the confirmatory analysis runs **once**, on every attempt labeled when labeling closes, with no interim looks. Labeling closed on 2026-12-09 at 154 attempts, a stopping point decided before any confirmatory analysis was run, and the test ran once that day. Apart from §6.1, §11 and the result lines in the summary and abstract, this report was drafted before then, under the same rule.

## 3. Data

**Population.** Men's UFC fights, 2018–2026, with at least one RNC attempt (A1). Women's fights are left out because finishing may differ and about 150 attempts can't power that comparison. Findings apply to men's divisions only.

**Sampling.** Watching full fights at random to find chokes would take hundreds of hours, so the study uses a hybrid design (PREREG §2). Each attempt records how its round was found (`found_via`), and the analysis adjusts for it.
- **Finish list.** Rounds known from UFC statistics to end in an RNC (677 such finishes). This makes labeling fast but inflates the overall finish rate.
- **Failure rounds.** Rounds that UFC statistics flag with submission attempts, plus long-control rounds added for computer training (A6). These supply most failed attempts.
- **Random subset.** About 10 fights drawn at random with a fixed seed, to be watched in full for an honest base rate. One of the ten was a women's fight and is excluded without replacement (A1). At close, only 2 of the nine had usable video, and both were labeled; they are the only two drawn fights that ended in an RNC finish, so they can't give an unbiased base rate (§6.1).

**Every** RNC attempt in a watched round is labeled, including failed attempts before a finish in the same round. **Per-fighter caps:** at most 5 rounds as the attacker and 20 attempts per attacker (A3, A4), so no single specialist dominates. **Source:** the live broadcast feed only, no replays ([FOOTAGE.md](../FOOTAGE.md)).

**What the sample can and can't say.** Because most attempts come from finish-list rounds, the overall finish rate in this sample is far above the real world. **Rates should be compared with each other, never read as real-world chances.** Comparisons between details are less affected but not immune: a round ends only once, so in finish-list rounds every earlier attempt is a failure, and failures against defenders who survived the whole round are underrepresented. That is why failure rounds and the random subset matter, and why the pilot also checked each round's first attempt.

**Size.** Labeling closed on 2026-12-09 at **154 labeled RNC attempts**, reaching A10's target of about 150 ([decision log](../internal/DECISIONS.md)). The pilot report covered the first 75 attempts from 43 fights. **83 attempts entered the primary model** (45 finishes, 43 attackers; 78 after the dated correction, §6.1): one-arm chokes, attempts that end before the landmark plus 2 s, attempts ended by the bell, attempts with no round clock, attempts with an unclear code and the 2 attempts over the per-fighter cap drop out (§6.1).

## 4. Coding

### 4.1 What counts as an attempt
- The attacker has back control.
- The choking arm is across the neck, under the chin or over the jaw.
- The second hand is working to lock it.

If the choke is reset in under 2 seconds without losing the back, it is still the same attempt ([LABEL_SCHEMA.md](../../phase3_labels/LABEL_SCHEMA.md)).

### 4.2 The 2-second landmark and blinding
A labeling tool written for this project ([tools/labeler/](../../tools/labeler/)) pauses the video 2 seconds into each attempt and asks a fixed panel of questions *before* the outcome is visible: arm position, grip type, leg control, the defender's two-on-one, chin tucked, choking hand hidden, defender flattened. Coding at a fixed early moment, blind to the outcome, prevents the natural bias of describing finished chokes as "tighter". There is no "deepest point", "ever reached" or "time held" predictor, because those leak the outcome: longer attempts have more time both to change and to finish (PREREG §4).

Changes after the landmark (for example the grip switching to a figure-four) are logged with their time since the start (A2). They are used only descriptively and in the secondary hazard model, never as primary predictors.

**A known weakness of the blinding:** on finish-list rounds the coder knows the round ends in a choke, even though the outcome of the attempt on screen is hidden at the landmark.

### 4.3 Code book
[FACTORS.md](../../research/rnc_science/FACTORS.md) is the single code book. The primary factors are the arm, leg control and the two-on-one, plus time left in the round as an adjustment. The grip is coded as one style tag at the landmark (figure-four, palm-to-palm, gable, wrist pull, short choke, one arm, unclear) and as the full sequence of grips seen. Exploratory fields include the hidden hand, the flattened defender, chin tuck, upper-body control (A2) and damage going in (A5). An illustrated version is in the [code book page](../rnc_codebook.html).

### 4.4 Outcomes
- **Success:** tap, referee stoppage or unconsciousness.
- **Failure:** escape or position change.
- **Censored:** the round ends first ("bell"). Left out of the primary model, counted as censored in the hazard model.
- **Atypical chokes** (one-armed or chin-linked) are tagged and kept out of the primary model, but counted and reported separately (PREREG §3).

### 4.5 Quality control and reliability
**Automated checks** run on every save: overlapping attempts, impossible times, mismatches with official finish times, out-of-scope fights and cap violations. A 2026-11-22 cleanup applied a known tap-time fix, dropped one duplicate, and kept rows with on-screen clock errors, tagged `clock_estimated` so a sensitivity check can leave them out ([decision log](../internal/DECISIONS.md)). Before the confirmatory run, two more checks were settled and recorded: the per-fighter cap (2 Oliveira attempts left out) and two missing `found_via` values filled in from the round lists (decision log, 2026-12-09).

**Reliability: planned but not done (a deviation).** The frozen plan (PREREG §7) asked for a second rater on at least 30 attempts, with Cohen's kappa (κ, agreement beyond chance, 0 to 1) per factor; a factor with κ below 0.4 would be reported as "not reliably codable from broadcast". A8 weakened this to a self re-code of 20–30 attempts plus a second rater on about 15. **Neither check was done.** On 2026-12-09 the owner dropped both parts of the reliability check, because this is a solo project not aimed at journal publication, no second rater was available and the check would take a lot of labeling time (A11).

Consequences, stated plainly:
- Every factor comes from one coder whose consistency is unmeasured.
- The κ < 0.4 rule can't be applied, so no factor can be flagged as "not reliably codable". Some details, especially grip and squeeze direction, are hard to see on a broadcast, and their codes may be noisier than the arm or the legs.
- The agreement scores of the computer's detail readers (§8) compare a model with this one coder. They are **not** a measure of inter-rater reliability.

## 5. Analysis plan

The confirmatory analysis is fixed in PREREG §7–8 and implemented in [prereg_analysis.py](../../research/rnc_science/prereg_analysis.py).

- **Primary model:** Firth logistic regression (a version of logistic regression that removes small-sample bias; Firth 1993) of finish vs failure on H1, H2, H3 and time left in the round, at most 4 degrees of freedom. Effects are reported as **odds multipliers** (odds ratios) with profile-likelihood 95% intervals.
- **H4:** a separate Firth model with the grip rank as one number and the arm held fixed, on attempts saved after 2026-11-01 only (A7).
- **Sensitivity checks:** (a) a cluster bootstrap by attacker, since one attacker can have several attempts; (b) "unclear" codes set to each extreme; (c) attempts with a camera cut left out; and, per A6, every result also without the long-control rounds.
- **Secondary:** a discrete-time hazard model in 1-s bins, with finish and escape as competing outcomes and the bell as censoring. It can use the time-varying states from the change log (A2).
- **Decision rule:** §2.1.

**Tested before use.** The script was run on simulated data with known effects: its 95% intervals contained the true value 95–100% of the time ([self-test](../../research/rnc_science/prereg_analysis_selftest.txt)).

**How much the data can say (power).** Simulating the exact pre-registered test with the pilot's group sizes ([POWER_NOTE.md](../../research/rnc_science/POWER_NOTE.md), update 2026-11-03): at about 150 labeled attempts (about 90 eligible), H1 would come out *supported* 33% of the time if the labels-only pilot effect is the true one, H2 0% and H3 10%. Under the larger effects coaches expect, H1 and H3 become much likelier. So **"inconclusive" is the most likely outcome for most hypotheses**, and this report treats it as a result, not a failure (simulated estimates, 60 runs per cell, about ±6 points). With about 150 labeled attempts in total, only part of them are new since 2026-11-01, well below the 75 new attempts A7 planned for H4, so H4 is likely to be inconclusive too (A9; an estimate, not simulated).

## 6. Results

### 6.1 Confirmatory test

All numbers in this section come from [reports/prereg_analysis.md](../../reports/prereg_analysis.md), which the analysis scripts write. The primary test ran once, on 2026-12-09, after labeling closed.

**Sample.** Labeling closed at **154 labeled RNC attempts** (A10). Before the run, the 2 attempts of Oliveira–Chandler 2 were left out because Oliveira had passed the 5-round cap (A4; [decision log](../internal/DECISIONS.md), 2026-12-09). **83 attempts entered the primary model as run: 45 finishes, from 43 different attackers** (78 after the dated correction below). The rest dropped out under the frozen rules (§4): attempts ended by the bell, one-arm chokes, attempts shorter than the landmark plus 2 s, attempts without a usable round clock, and attempts with an "unclear" code on the arm, legs or two-on-one.

**Primary model (H1–H3).** An odds multiplier above ×1 means more finishes, below ×1 fewer.

As run on 2026-12-09:

| Hypothesis | Prediction | Odds multiplier | 95% interval | Verdict |
|---|---|---|---|---|
| H1 arm under the chin | more finishes | **×3.91** | 1.46 to 11.44 | **supported** |
| H2 strong legs (body triangle or both hooks) | more finishes | ×0.64 | 0.24 to 1.64 | inconclusive |
| H3 defender's two-on-one | fewer finishes | ×1.87 | 0.70 to 5.29 | inconclusive |
| time left in the round (per minute) | adjustment | ×0.88 | 0.70 to 1.09 | — |

- **H1 is supported.** With the arm under the chin at the 2-s landmark, the odds of a finish were about four times higher than with the arm over the jaw, and the interval excludes "no effect".
- **H2 and H3 are inconclusive**, and both estimates lean the *opposite* way to the prediction: strong legs went with slightly fewer finishes, and the defender's two-on-one with more. Neither interval excludes ×1, so neither is a finding in either direction.

**Sensitivity checks on H1** (pre-registered, §5). H1 stays supported in every one:

| Check | H1 odds multiplier [95% interval] |
|---|---|
| (a) cluster bootstrap by attacker | 3.91 [1.35, 18.38] |
| (b) "unclear" codes counted as 0 (n = 85) | 4.36 [1.64, 12.75] |
| (b) "unclear" codes counted as 1 (n = 85) | 3.28 [1.26, 9.20] |
| (c) attempts with a camera cut left out (n = 82) | 4.42 [1.61, 13.38] |
| (d) adjusted for selected vs random fights (n = 83) | 3.81 [1.43, 11.15] |

H2 and H3 stay inconclusive in every check.

**Without the long-control fights (A6).** Dropping the 13 long-control fights (40 rows) leaves 68 attempts, and H1 becomes ×2.96 [0.95, 9.72]: the same direction and about the same size, with a wider interval because those fights supplied many of the failures (13 of 38); the second-by-second model below still clears ×1 there (2.29 [1.05, 5.52]).

**Second-by-second model** (secondary, §5). A discrete-time hazard model asks, for each second an attempt is still going, how likely it is to finish in that second (85 attempts: the 83 above plus 2 ended by the bell; 792 seconds at risk). It points the same way as the primary model: with the arm under the chin at the landmark, the chance of a finish in any given second was about twice as high, **×2.34 [1.11, 5.43]**. Legs (×0.88 [0.46, 1.72]) and the two-on-one (×1.47 [0.75, 2.86]) show nothing clear. The confirmatory verdicts are the primary model's; this model is a check on them.

**H4, grip ladder (A7).** Tested only on the **51 attempts** (as run; 50 after the correction) saved after 2026-11-01 (A7 planned 75), with the arm held fixed.

| Grip at the landmark | Finished |
|---|---|
| 0: one arm, short choke | 0 of 16 |
| 1: palm-to-palm, gable, wrist pull | 5 of 16 |
| 2: figure-four | 13 of 19 |

Each step up the ladder multiplied the odds of a finish by **×6.58 [2.54, 22.92]: supported.** Said plainly, the support comes mainly from the one-arm chokes in this sample never finishing (0 of 16). The ladder test can't separate that from the step between the middle grips and the figure-four.

**Dated correction (2026-12-10).** Two problems were found after the results above had been seen. (1) Six attempts were in the data twice: the two random-subset fights with video had already been labeled from the finish list, and one Poirier–Saint Denis attempt was in twice. PREREG §2 counts attempts with duplicates removed; the analysis script did not. The owner kept the random-subset copies as the better-labeled ones. (2) The owner re-graded Oliveira–Gamrot on the replay: at the 2-s mark it is a one-arm choke over the jaw, so it leaves the primary model. With both corrections the primary model has **78 attempts** (42 finishes, 43 attackers): **H1 ×3.51 [1.29, 10.37], supported**; H2 ×0.68 [0.25, 1.77] and H3 ×2.05 [0.76, 5.88], inconclusive; H1 stays supported in checks (a)–(c). H4 on 50 attempts: ×6.38 [2.44, 22.41], supported (one arm 0 of 15). Keeping the finish-list copies instead gives H1 ×3.33 [1.20, 10.00], also supported. No verdict changes. The hazard model, check (d) and the A6 check were not re-run ([results](../../reports/prereg_analysis.md), dated correction).

The grip at 2 s is not the whole story. Across all labeled attempts (a count, not a test), 44 started one-armed at the landmark: of the 21 that later got the second hand on, 7 finished; of the 23 that stayed one-armed, 1 did ([report](../../reports/prereg_analysis.md), one-arm section). So a choke that *stays* one-armed almost never finishes, but a one-arm start can still become a real choke. (Arm under the chin, held fixed: ×3.63 [0.88, 17.47]. Without the long-control fights, H4 stays supported: ×10.11 [2.75, 88.32], n = 31.)

**Base finish rate: not measurable.** The random subset was meant to give an honest real-world finish rate (§3). Only 2 of its 9 eligible fights had usable video, and those 2 are the only drawn fights that ended in an RNC finish, so each holds at least one finish by construction. Any rate from these 2 fights would run high, so no base rate is given.

**Hints found in the same data (not tested on fresh fights).** Two patterns came from extra analyses the owner asked for after the results above had been seen. They are exploratory: the same attempts suggested the idea and then "tested" it, so they can't confirm anything.
- **Figure-four vs the other two-hand grips** (one-arm chokes left out, arm held fixed): figure-four finished 36 of 52, other two-hand grips 9 of 24; odds multiplier ×3.39 [1.22, 9.92] on all 76 such attempts.
- **The arm followed every second** instead of frozen at 2 s (with a 1-s delay so the end of the choke can't leak the outcome): an arm under the chin, as it stood a second earlier, went with a per-second finish chance ×2.87 [1.28, 7.63]. It did not predict finishes any better than the 2-s snapshot (per-second Brier 0.0552 vs 0.0554, a tie).

Both are reported here on the existing attempts, with that caveat. PREREG amendment A12 also writes them down as **H5** (arm followed every second) and **H6** (figure-four vs other two-hand grips), so that a future batch of new fights can give them a clean test; no new fights were labeled in this study, so that test hasn't happened. A check on the 15 fights first labeled on 2026-12-09 points the same way, but those fights are part of the data that suggested the ideas and are too few to judge (H5 ×5.15 [0.98, 34.92]; H6 ×3.89 [0.26, 87.97]).

**Deviations from the plan, all reported:**
- **Reliability check dropped** (A11; §4.5): every factor comes from one coder.
- **Random subset mostly missing:** 7 of 9 fights had no usable video, so no base rate (above).
- **Five pre-specified analyses coded late.** The hazard model, H4, the base rate, sensitivity check (d) and the A6 check were in the plan but not in the first analysis script. They were coded after the primary result had been seen, following the pre-registered rules, sharing the primary script's exclusions, with nothing tuned or added; where the plan was not explicit, the reading was written into the script before the single run ([report](../../reports/prereg_analysis.md), flagged ⚑ items).
- **Per-fighter cap applied:** 2 Oliveira attempts left out (A4).
- **H4 sample smaller than planned:** 51 new attempts as run (50 after the correction) instead of 75 (A7).

![Figure 1. Forest plot of the confirmatory results: odds multiplier for a finish with 95% interval, log scale.](../media/forest_prereg.png)

*Figure 1.* Each dot is an odds multiplier and each line its 95% interval. A line that doesn't cross the dashed ×1 line is a clear result in that direction. Black: the pre-registered tests. Grey: checks on H1. Hollow: hints found in the same data, not tests. Made by [forest_plot.py](../../research/rnc_science/forest_plot.py) from the numbers in [prereg_analysis.md](../../reports/prereg_analysis.md), as run, before the 10 December correction; no verdict changed.

### 6.2 Pilot results (exploratory, already published)

The pilot at 75 attempts (74 analysable, 43 fights) was published on 2026-11-01 as an exploratory report: [PILOT_REPORT.md](PILOT_REPORT.md) §5. In short, the arm under the chin, the figure-four, the hidden choking hand and the flattened defender went with more finishes, and leg control did not help a single attempt finish; with the labels alone, **every effect's interval included "no effect"**. Those attempts are part of the confirmatory sample, and the pilot was one of about 25 exploratory looks at them, so its patterns are hints, not results.

### 6.3 Time on the neck (pilot, exploratory)

In the pilot, finished chokes took a median of 9.6 s from the start of the attempt to the tap, and failed attempts lasted just as long ([PILOT_REPORT.md](PILOT_REPORT.md) §5.3). The finish median sits near the 9.0 s from lock to unconsciousness measured by Stellpflug et al. (2020), but the clocks differ (attempt start to a mostly conscious tap here), so it is not a validation.

Among attempts still going, few finished in the first 5 seconds; after that, the share finishing per 5-s block stayed roughly flat instead of climbing with time ([time_curve.md](../../reports/time_curve.md)). This is why the replay model in §7 has no time ramp.

![Figure 2. Share of attempts still going that finished in each 5-s block of time on the neck, pilot sample (74 attempts); bars are 95% ranges.](../media/time_on_neck.png)

*Figure 2.* Pilot sample, finish-enriched: compare the blocks with each other, not with the real world.

## 7. Applied model: the replay finish chance

Separately from the frozen study, the project built a **finish model** for replays: given the position visible right now, what is the chance this attempt finishes? It is a product, not a test. It may use expert estimates and position changes after the landmark, and it changed freely during the project ([model spec](../MODEL_SPEC.md) §8). None of its numbers count as a study result.

**How it works** ([model spec](../MODEL_SPEC.md) §2–3).
- **Finish chance (attacker):** a logistic model of the current position (arm, grip, legs, two-on-one, hidden hand, flattened). Its weights start from expert estimates, given as "out of 100 of these positions, how many finish?" cards and from the evidence review, and are then updated by the labels. Each card counts as a few pretend attempts, so the labels dominate where they are plentiful.
- **Defender HP:** a running estimate of blood flow lost, from physiology (about 9 s of a full squeeze to unconsciousness), not fitted. It is a readable estimate for viewers, not a measurement: in the pilot only 8 of 40 finishes reached HP 0, because fighters usually tap while conscious ([hp_check.md](../../reports/hp_check.md)). The screens stop it at 5 until a finish.
- **Current version, v0.8b** (owner-approved 2026-12-08; refit on the corrected labels 2026-12-10, same model): body triangle, both hooks, chin tucked and attacker fatigue are locked at no effect (×1.00), and in a deep lock a two-on-one keeps half its effect. The expert estimates were given after about 40–60 attempts had been labeled, so they aren't fully independent of the data.

**How well it does.** Scored on **142 attempts from 74 fights** (the 148 unique attempts minus those left out under the cap or ended by the bell), each fight predicted by a model that never saw it (from the top box of [MODEL_SPEC.md](../MODEL_SPEC.md); [refit report](../../reports/refit_v08b_2026_12_10.md)). The Brier score is the average squared error of a probability forecast: 0 is perfect, and always guessing the average scores about 0.25.

| Forecast | Brier | Always guessing the average | Difference (95% range) |
|---|---|---|---|
| At the 2-s landmark | 0.208 | 0.246 | −0.038 (−0.068 to −0.005) |
| Following the position as it changes | 0.195 | 0.246 | −0.051 (−0.078 to −0.023) |

- **The most important caveat:** a guess that knows only whether a round came from the finish list or from the failure candidates scores **0.190**, a tie with the model (+0.018, −0.031 to +0.069). So the model's gain over the average may come from how rounds were picked. The labels don't show it reading positions better than that.
- **Calibration slope 0.75**, where 1.0 means the forecasts are spread just right: its numbers are somewhat too extreme.
- The same model fit on the first 116 attempts (2026-12-08) scored 0.217 vs 0.251 at the 2-s landmark, within noise ([rerun report](../../reports/rerun_v07c_v08.md)).
- An earlier, richer version (v0.7c) did not beat v0.8b on the 45 attempts labeled after v0.8 was chosen (0.174 vs 0.173), under a rule fixed in advance, so the simpler model stays.

![Figure 3. Odds multipliers per factor in finish model v0.8b (expert estimates plus labels). ×1 = no effect.](../media/effects_v08b.png)

*Figure 3.* Odds multipliers in the applied finish model v0.8b: ×2 means the odds of a finish double. These blend expert estimates with the labels, and four factors are locked at ×1.00 by design, so **they are not the confirmatory test** (§6.1) and not evidence for or against H1–H4.

![Figure 4. Calibration of finish model v0.8b on held-out fights.](../media/calibration_v08b.png)

*Figure 4.* On fights it never saw, the model was close at the top: of the attempts it rated about 80%, about 80% finished. Its lower numbers are less reliable: when it said about 20%, about a third finished.

**Case study.** In a replay of Pantoja vs Asakura (round 2), scored by v0.8b fitted without that fight, the finish chance sits low while the arm is over the jaw, jumps when the figure-four locks under the chin, and dips slightly when Asakura fights the hand again ([animated panel](../media/pantoja_asakura_panel.gif); the readouts come from hand labels in replay, not from the computer).

**Try it.** The [Finish Explorer](https://nathanielbierig.github.io/RNCV/explorer/) runs the same model in a browser: set the arm, grip, legs and hand fight and watch the finish chance and HP. No footage.

## 8. Automatic reading from video

All scores below are on fights left out of training, from [CV_RESULTS.md](../../reports/CV_RESULTS.md) unless marked. **ROC-AUC** measures how well a score ranks positives above negatives (0.5 = guessing, 1 = perfect). **Kappa** measures yes/no agreement with the hand labels beyond chance; the bar is 0.40.

### 8.1 Why not skeletons
Off-the-shelf pose models, which find each person's joints, fail in tangled grappling. On 48 hand-checked frames, every pipeline tried tracked both fighters correctly in only 1–4 of them, because the person detector never proposed a clean skeleton for the choker ([pose review](../../archive/research/pose_review/REVIEW.md)). So the computer side uses general-purpose image features (CLIP, Radford et al. 2021) of the fighters instead.

### 8.2 Results by stage

| Stage | Score (95% range) | Compare with | Start time |
|---|---|---|---|
| Back-attack detector, per frame (58 fights, one held out at a time) | ROC-AUC 0.79 (0.75 to 0.84) | 0.50 guessing | none needed |
| Detector: attempts it overlaps | 90% (105 of 117) | 62% for the same detections placed at random | none needed |
| Arm position reader, under chin vs over jaw (84 attempts) | ROC-AUC 0.72 (0.57 to 0.84); kappa 0.37 | 0.50 guessing; bar 0.40 | hand-given |
| Arm position reader inside the pipeline (68 attempts) | ROC-AUC 0.69 (0.54 to 0.84); 63% right | 69% for always saying "under chin" | detector |
| Opponent-flattened reader (114 attempts) | ROC-AUC 0.73 (0.60 to 0.85); kappa 0.34 | 0.50 guessing; bar 0.40 | hand-given |
| Leg control, body triangle (88 attempts) | ROC-AUC 0.42 (0.29 to 0.57) | 0.50 guessing | hand-given |
| Grip, figure-four (80 attempts) | ROC-AUC 0.44 (0.28 to 0.62) | 0.50 guessing | hand-given |

- **The detector finds back attacks, not choke starts.** It flags 41% of the footage, though only 7% is inside an attempt; only 32% of its detections touch an attempt; it makes 0.58 false positives per minute; and it does not find the start. Some of its "false positives" are probably real back control without a choke, which was rarely labeled, so the false-positive count is too high by an unknown amount.
- **More of the same data is unlikely to help the detector:** with 25, 50, 75 and 100% of the fights it scored 0.78, 0.78, 0.79, 0.79 ([learning curve](../../reports/learning_curve.md)).
- **The arm position reader is fragile.** Adding 5 attempts moved it from 0.75 / kappa 0.44 to 0.72 / 0.37, and its setup was chosen after a first result on these attempts.
- **The flattened reader may partly read the camera shot:** on 88 of these attempts the whole frame scores nearly as well as the fighter crop (0.78 vs 0.81).
- **Grip, legs and the defender's hands are not readable** so far.

### 8.3 Clean new-fight tests (scored once each, 2026-12-08 and 2026-12-10)
The parts were frozen (commit `010f45e`) and the pass bars fixed before any score was seen, then scored once on 3 new fights no model had seen: 6 RNC attempts (5 over the jaw, 1 under the chin) in 59 minutes of footage ([report](../../reports/newfight_test.md)). **Very few attempts:** one call more or less changes a score a lot.

| Part (frozen version) | Score | Bar | Result |
|---|---|---|---|
| Choke-on light: attempts caught | 6 of 6 (100%) | ≥ 50% | passed |
| Choke-on light: false positives per minute | 0.73 | ≤ 1.0 | passed |
| Choke-on light: per second | ROC-AUC 0.96 (0.94 to 0.96) | none | |
| Arm position reader | kappa −0.29; ROC-AUC 0.00 | ≥ 0.40 | not passed |
| Opponent-flattened reader | kappa 0.33; ROC-AUC 0.67 (0.00 to 1.00) | ≥ 0.40 | not passed |

- The **choke-on light** says whether a choke is on, not how good it is. Adding it to the finish model made the 2-s Brier slightly worse (+0.005, 95% range +0.002 to +0.009), so it stays out of the odds and is a demo indicator only ([report](../../reports/light_in_odds.md)). Its counting (a 1-s span) differs from the detector's 2-s span, so the two are not comparable.
- The **arm position reader's** single under-chin attempt scored lowest. Its new-fight scores sat at 0.31–0.54, near the 0.5 cut-off; many real attempts sit between under the chin and over the jaw, so mid-range scores are not necessarily wrong. With one under-chin attempt the test can't tell bad luck from a real weakness.
- The **flattened reader**'s whole-frame check scored the same ROC-AUC (0.67), so it may read the camera shot.

**Second clean test (scored once, 2026-12-10).** The same frozen parts and bars on 12 more fights first labeled 2026-12-09 that no part had trained on: 25 attempts, balanced this time (11 over the jaw, 11 under the chin, 3 unclear). The light was scored only on the 6 fights whose attacker was not in its training: 7 attempts, 74 minutes ([report](../../reports/newfight_test2.md)).

| Part (frozen version) | Score | Bar | Result |
|---|---|---|---|
| Choke-on light: attempts caught | 3 of 7 (43%) | ≥ 50% | **not passed** |
| Choke-on light: false positives per minute | 0.70 | ≤ 1.0 | passed |
| Choke-on light: per second | ROC-AUC 0.83 (0.71 to 0.92) | none | |
| Arm position reader (19 attempts) | kappa −0.19; ROC-AUC 0.43 (0.00 to 0.70) | ≥ 0.40 | not passed |
| Opponent-flattened reader (23 attempts) | kappa 0.35; ROC-AUC 0.79 (0.67 to 0.96) | ≥ 0.40 | not passed |

**Both tests together (descriptive, not a new pass/fail).** Over 15 new fights the light caught **9 of 13 attempts** (0.71 false positives per minute, per-second ROC-AUC 0.91, 0.83 to 0.95); the arm position reader scored ROC-AUC 0.51 (0.13 to 0.73) on 25 attempts, which is chance; the flattened reader scored 0.74 (0.57 to 0.92) on 29, about as well as the whole frame (0.77), so it may still read the camera shot ([CV results](../../reports/CV_RESULTS.md)).

### 8.4 Odds and timing from video alone (dated record, 2026-11)
An earlier exploratory test fed image features from the first 2–6 seconds of each attempt, with the start given by hand, into an odds and timing model on 73 attempts ([auto_odds.md](../../reports/auto_odds.md)). It did not beat guessing the average: Brier 0.256 vs 0.257 at best, and a median timing error of 3.2–3.4 s against 3.4 s for guessing the median. Public strike statistics alone did no better in a useful way. **The computer can't give useful odds or timing from pixels yet.**

**Demo.** A [footage-free replay of Oliveira vs Gamrot](../media/oliveira_gamrot_nopixels.gif) shows pose keypoints, the detector and the choke-on light on a blank background. The light shown there was retrained without that fight and the same attacker's other fights, so it never saw the fight it is lighting up.

**A limit on the goal.** Even perfect automatic labels could only match the hand-labeled model, and that model only ties a guess that knows how the rounds were picked (§7). So success here means "clearly better than chance", not a sure prediction.

## 9. Limitations

- **Small, finish-heavy sample.** Most attempts come from finish-list rounds, so the overall finish rate is inflated and intervals are wide. The random subset that would give an honest base rate was mostly missing: only 2 of 9 fights had video, so no base rate could be measured.
- **One coder, reliability unmeasured.** The planned reliability check (PREREG §7, A8) was dropped (§4.5, A11). No factor can be flagged as unreliable, and hard-to-see details may be noisy.
- **Weak blinding on finish-list rounds.** The outcome is hidden at the landmark, but the coder knows a finish-list round ends in a choke.
- **Attempts in a round aren't independent.** A round ends once, so in a finish round every earlier attempt failed, and attackers had usually improved their grip by the last one. The cluster bootstrap by attacker addresses part of this.
- **Low power.** The simulated power in §5 makes "inconclusive" the most likely verdict for most hypotheses. Inconclusive means "too little data", not "no effect".
- **Many exploratory looks.** About 25 exploratory analyses ran on the pilot's 75 attempts. Some patterns will be chance; only the pre-registered test counts.
- **Broadcast views** sometimes hide the hands, and camera cuts hide parts of attempts. Some details are coded "unclear".
- **Per-attempt scoring can't credit position retention**: leg control may keep the attacker on the back for more attempts without making any one of them likelier to finish ([pilot](PILOT_REPORT.md) §6).
- **Unlabeled confounders:** the cage, fatigue, and damage before the back take (labeled only from A5 on, exploratory).
- **The applied model** rests partly on expert estimates given after some labels were seen, and it was chosen on the same held-out score. It only ties a guess that knows just whether the round was picked because it ends in a choke finish (§7). It is a replay tool, not evidence.
- **The vision results** come from one coder's labels on a finish-enriched sample; the two clean new-fight tests were small (13 attempts for the light, 25 for the arm reader).
- **Footage supply:** free official footage covers only part of the target sample; some rounds use other uploads.
- **Men's UFC only**, 2018–2026.

## 10. Ethics and data

- **No footage is redistributed.** UFC video is watched from legitimate streams; short local clips of individual attempts, used for the computer-vision work, stay on one laptop and are never uploaded to git, Kaggle, cloud drives or social media ([FOOTAGE.md](../FOOTAGE.md)). Downloading such clips breaks the platforms' terms; this is a personal-research risk the project accepts knowingly and limits by never sharing the clips.
- **Only derived data is published:** timestamps, labels, statistics, numeric image features, pose keypoints and charts. Public visuals are footage-free renders (skeletons on a blank background) and plots.
- A release check scans the repository and its history for video files and secrets before any public release.
- Fighters are public athletes in televised bouts; the data describe positions in those bouts, nothing personal.

## 11. Discussion

This section separates three kinds of statement: **findings** (the pre-registered verdicts in §6.1), **hints** (patterns in the same data, not tested), and **interpretation** (possible explanations, marked as such, that this study did not test).

### 11.1 What the findings say

**The arm under the chin matters (H1).** It is the clearest result of the study. At the 2-s landmark, an arm under the chin went with about three and a half to four times the odds of a finish compared with an arm over the jaw (×3.51 after the correction, ×3.91 as run), and the result held in checks (a)–(d) and in the second-by-second model (§6.1). That fits how a blood choke works (§1): the arm under the chin reaches the arteries, while a forearm on the jawbone rests on bone. For an attacker the coaching point is old, but now it is counted: getting the arm under the chin early is the detail most clearly tied to the finish. For a defender, keeping the chin down and the arm on the jaw is the mirror image. How big the effect is remains uncertain: the interval runs from ×1.29 to ×10.37 (×1.46 to ×11.44 as run), and in a small sample a result that clears the bar tends to overstate the true size somewhat.

**Two hands beat one (H4).** The grip ladder is supported, but mainly because one-armed chokes in the H4 sample never finished. What the data say plainly is that a choke almost always has to become a two-handed choke to finish: one-arm starts that got the second hand on finished 7 times in 21, and those that stayed one-armed once in 23 (§6.1, a count, not a test). Whether the figure-four beats the other two-hand grips is a hint (×3.39), not a finding: it was found in the same attempts that suggested it.

**Legs and the two-on-one: inconclusive (H2, H3).** Neither result rules out an effect in either direction. Both estimates lean the opposite way to the prediction, which is worth noting but is not evidence against the coaching view: the intervals are wide, and the power forecast (§5) gave these two tests little chance of a clear result at this size. "Inconclusive" here means "too little data", not "no effect".

### 11.2 Interpretation: why legs and the two-on-one might lean the "wrong" way

*These are possible explanations, not findings. The study did not test them.*

- **Legs may help a fighter chain attempts rather than finish one.** Strong leg control (a body triangle or both hooks) keeps the attacker on the back. A fighter who stays on the back can try again and again, and every attempt that fails before the last one is counted as a failure. So leg control could raise the chance of *eventually* finishing while making no single attempt likelier, or even looking slightly worse per attempt. The pilot raised the same idea ([pilot report](PILOT_REPORT.md) §6; [back exposures](../../reports/back_exposures.md)), and it is why per-attempt scoring can't credit position retention (§9). Testing it needs a different unit: the whole stretch of back control, not the single attempt.
- **The two-on-one may mark a choke that is already deep.** A defender reaches for the choking arm with both hands mostly when the choke is a real threat. So at the 2-s landmark the two-on-one may be a sign that the choke is already in, rather than a cause of escapes. That would make it look neutral or even positive in a model that can't tell how deep the choke was. A study that times when the defender's hands arrive, compared with when the choke locks, could separate the two.

### 11.3 Hints for a future study

Two patterns are worth testing on new fights, and PREREG amendment A12 writes them down as H5 and H6 so that a future labeling batch can test them cleanly:
- **The arm position as it changes** (H5): following the arm every second gave a similar effect to the 2-s snapshot (×2.87), but did not predict finishes any better.
- **Figure-four vs the other two-hand grips** (H6): ×3.39 on the attempts already seen.

The grip followed every second (does getting the second hand on, at any moment, raise the chance of a finish?) is a natural third. Damage before the back take (A5) is a further candidate; it was recorded only for later attempts and was never tested.

### 11.4 What a computer can and can't read

The details that matter most here are among the hardest for a computer to see on a broadcast. The arm position reader is weak and passed neither clean new-fight test (at chance over both), and the grip and the legs can't be read so far (§8). The back-attack detector finds back attacks, not the second a choke starts, and the choke-on light passed its first small new-fight test but failed the second (9 of 13 attempts caught over both), and says only whether a choke is on, not how good it is. So for now the study's findings come from hand labels, and an automatic finish chance from video alone would not beat guessing the average (§8.4).

### 11.5 What a follow-up would need

- **Random fights with video**, to get an honest base finish rate. This study could not measure one (§6.1).
- **A second rater** on part of the attempts, to check that the arm, grip and legs can be coded consistently (dropped here, A11).
- **More new fights**, labeled after A12, for a clean test of H5 and H6, and more attempts in general: the H4 test had 51 of the 75 attempts planned (50 after the correction), and the legs and two-on-one tests were underpowered.
- **A back-control unit of analysis**, to test whether leg control helps a fighter chain attempts.

The limitations in §9 apply to all of this: one coder, a finish-heavy sample, and attempts within a round that aren't independent.

## 12. References

- Firth D (1993). Bias reduction of maximum likelihood estimates. *Biometrika* 80:27–38.
- Nimura Y, Higaki E, Motohashi K, Yokoyama T (2022). Review of judo choke experiments. *Arts & Sciences of Judo* 2(1):36–44 (title paraphrased; see the [evidence review](../../research/priors_evidence/EVIDENCE.md)).
- Radford A, et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML.*
- Stellpflug SJ, Menton TR, Dummer MF, Menton WH, Corry JJ, LeFevere RC (2020). Time to loss of consciousness from locked chokes in mixed martial arts. *International Journal of Performance Analysis in Sport* 20(4):720–728. doi:10.1080/24748668.2020.1780873 (title paraphrased; see the DOI).
- Stellpflug SJ (2020). Choke submissions in UFC history, 1993–2020. PMID 33347362.
- Project documents: [PREREG.md](../../research/rnc_science/PREREG.md), [FACTORS.md](../../research/rnc_science/FACTORS.md), [LABEL_SCHEMA.md](../../phase3_labels/LABEL_SCHEMA.md), [POWER_NOTE.md](../../research/rnc_science/POWER_NOTE.md), [MODEL_SPEC.md](../MODEL_SPEC.md), [CV_RESULTS.md](../../reports/CV_RESULTS.md), [EVIDENCE.md](../../research/priors_evidence/EVIDENCE.md), [PILOT_REPORT.md](PILOT_REPORT.md).
