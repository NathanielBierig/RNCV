# Speculative: can the arm reader's recipe read three more details? (2026-12-07)

GitHub issue 17 (legs), extended to two more details. **Speculative and exploratory:** one run, no tuning, not part of the pre-registered science.

## Step 1: is there enough data? (counted before any run)

Labeled RNC attempts with a value at the 2-s landmark (`labels.csv`, rows with `excluded_` dropped, `sub_type = rnc`), counted on the sample each test draws from:

| Detail | Crop used | Positive class (attempts / fights) | Negative class (attempts / fights) | Enough (≥ ~10 in the smaller class)? |
|---|---|---|---|---|
| Leg control (`control`) | NEW hips-and-legs crop, clips on disk (42 of 58 clips) | body triangle 36 / 19 | two hooks, one hook or none 56 / 37 | yes |
| Opponent flattened (`opponent_flattened`) | detector's fighter crop (`pair_crop`, cached features) | flattened 49 / 32 | not 69 / 38 | yes |
| Grip (`rnc_style` at the landmark) | existing neck crops (`data/crops/`) | figure-four 38 / 29 | other grip 47 / 25 | yes |

All labeled attempts (any source): legs 42 vs 76, flattened 49 vs 69, grip 50 vs 58. 16 labeled clips are no longer on disk, so the leg and grip tests use fewer attempts than the label file holds. The final count after the 1 to 4 s window is in the results.

Label notes: in the grip test 35 of the 58 "other grip" attempts (all sources) are `one_arm`, so it is partly "locked grip vs one arm". `opponent_flattened` has no blanks at all (69 False, 50 True), so "False" may partly be the labeler's default.

## Step 2: the bar (written before running)

- **Recipe, unchanged from `research/attempt_clf/arm_reader.py`** (its own functions are imported, not copied): CLIP ViT-B-32 (`laion2b_s34b_b79k`) features of the crop and its mirror image, logistic regression C = 0.1 with balanced classes, no training frames from before the attempt start, attempt score = mean over seconds 1 to 4, cut-off 0.5, label = the value at 2 s. Held out by fight joined with attacker (no attacker on both sides of a split), which is slightly stricter than plain leave-one-fight-out.
- **Measures:** attempt-level ROC-AUC with a 95% range from 2,000 fight-bootstrap resamples, and Cohen's kappa (κ). Guessing = 0.50 ROC-AUC, κ 0.
- **Pass bar: κ ≥ 0.40**, the bar used elsewhere. A ROC-AUC whose 95% range stays above 0.50 counts as "a signal", not a pass.
- **Three tries:** with three details tested at once, one may cross the bar by luck. A single pass is a lead to retest on new fights, not a result.
- **Earlier scores to compare** (`reports/factor_pilot.md`): body triangle 0.61 / κ 0.17 (fighter crop, 52 attempts), then 0.46 and 0.43 (neck crops); figure-four 0.53 / κ −0.02, then 0.32 and 0.45; opponent flattened: **never tested**. Those were *frame-level* ROC-AUC with C = 0.5 and other features, so they compare only roughly with this attempt-level score. Arm reader for reference: 0.72 / κ 0.37.

## Step 3: results (one run, 2026-12-07)

Script: `research/attempt_clf/clip_details_try.py` (new); leg crops: `tools/save_leg_crops.py` (new, 4,353 crops in `data/crops_legs/`, local only).

| Detail | Attempts / fights scored | ROC-AUC (95% range) | κ | Avg. of the two hit rates | Accuracy vs always-common | Earlier score | Verdict |
|---|---|---|---|---|---|---|---|
| Leg control (body triangle) | 88 / 41 (34 triangle) | **0.42** (0.29 to 0.57) | −0.13 | 44% | 45% vs 61% | 0.61 / κ 0.17, then 0.46, 0.43 | 🔴 null: at or below guessing |
| Opponent flattened | 114 / 60 (48 flat) | **0.73** (0.60 to 0.85) | 0.34 | 67% | 68% vs 58% | never tested | 🟡 signal, below the bar |
| Grip (figure-four) | 80 / 38 (37 figure-four) | **0.44** (0.28 to 0.62) | 0.02 | 51% | 51% vs 54% | 0.53 / κ −0.02, then 0.32, 0.45 | 🔴 null |

**None passes the bar (κ ≥ 0.40).** Opponent flattened is the only detail whose 95% range stays above 0.50; it scores about like the arm reader (0.72 / κ 0.37). As noted before the run, with three tries one of them could look this good by luck, so it is a lead to retest on new fights, not a result.

**Leg crop eye check** (24 random crops in seconds 1 to 4, 12 per class, one per clip; sheet in `data/crops_legs/_check/`, local only): 13 clearly show both fighters' hips and legs, 7 show them partly (fence, referee or a tight close-up in the way), 4 miss the legs (a standing fighter's back, heads against the fence, a blurry close-up). The misses come from the camera view, not the crop placement, and both classes are hit about equally (6 of 12 clear for body triangle, 7 of 12 for the rest). Coverage per class: body triangle 9.5 crops per attempt in seconds 1 to 4, others 9.0. Fallback crops (too few leg points): 29 of 4,353 (1% vs 0%). Crop placement was not changed after the check.

**Read on each:**
- **Legs:** the fair test from issue 17 (own crop, ~90 attempts) is still null, so "the legs never had a fair chance" no longer explains the earlier nulls. Likely reasons (guesses): the triangle is a small foot-lock detail, often behind the fence or the top fighter's body, and CLIP's whole-picture features don't single it out.
- **Flattened:** a whole-body posture, the kind of question the fighter crop already answers well for the attempt detector. Caveat: it may partly read the camera angle or the scene (e.g. side-on vs from above) rather than the posture itself; not checked here.
- **Grip:** neck crops read the arm's position (arm reader) but not how the hands lock. Likely the hands are too small or hidden at 224 px.

**Deviations from the arm reader's recipe (stated, not tuned):** the fighter-crop features come from the detector's cache at 2 frames per second (about 6 frames in seconds 1 to 4, against about 9 to 10 for the 4-per-second crops); 21 of 60 cached clips have no mirrored features, so for them the plain crop stands in for its mirror. No shuffled-label check was run here (the arm reader's showed the shared pipeline doesn't leak). Counts after the 1 to 4 s window are a little below the step-1 counts because a few crop windows no longer match re-timed labels.

**Limits:** one person's labels, a finish-enriched sample, no clean new-fight test, and `opponent_flattened` has no blanks (the "False" side may include some unchecked defaults).

**Next, if wanted:** score opponent flattened once on the clean new fights (`phase3_labels/NEW_TEST_FIGHTS.md`), set up like the arm reader's `--freeze` / `--new` before those fights are labeled. Legs and grip: park.

## Follow-up (same day, owner's go): camera-angle check and freeze for opponent flattened

**Camera-angle check.** Same recipe on the whole video frame (no crop), against the fighter crop, on exactly the same attempts (the 42 clips still on disk; whole-frame features newly computed at 2 frames per second, `--extract-frames`):

| Input | Attempts / fights | ROC-AUC (95% range) | κ |
|---|---|---|---|
| Fighter crop | 88 / 42 | 0.81 (0.69 to 0.91) | 0.50 |
| Whole frame | 88 / 41 | 0.78 (0.65 to 0.90) | 0.48 |

**Read:** the whole frame does almost as well as the fighter crop, so the check **cannot rule out** that the reader partly sees the camera angle or scene (more mat in view, a shot from above) rather than the posture. It doesn't prove that either: a flattened fighter also changes the whole picture. Cropping to the fighters adds little.

**Not a pass:** both scores on this subset are above the bar, but the subset was picked after the first run (clips still on disk). The pre-set test on all 114 attempts stays the result: 0.73, κ 0.34. The subset's higher numbers could be its mix of fights.

**Frozen for a clean test.** `research/attempt_clf/flattened_frozen_fights.txt` lists the 60 fights (116 attempts) of the first run. `clip_details_try.py --new` trains on those and scores once on any fight not in the list, writing `reports/flattened_new_fights.md`. The new fights first need their fighter-crop features (`attempt_clf.py --crop`). Tracked in GitHub issue 21 (`learning/tickets/flattened-reader.md`).
