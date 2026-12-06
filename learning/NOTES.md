# Teaching notes

## Lesson order
1 ROC-AUC, 2 CLIP + logistic regression, 3 what the detector measures, 4 pose model vs CLIP (question 5),
5 finish model, expert estimates, HP (question 4), 6 history.

## Corrections to the starting map (checked against code)
- The detector crop has no referee colour rule: pair_crop (research/attempt_clf/attempt_clf.py:29-45) takes the pose
  model's person boxes, keeps the top one plus overlapping ones, pads. src/referee.py is used for the arm reader's
  crops (tools/save_neck_crops.py) and demos.
- Current pipelines don't use skeletons: boxes (detector) and head points (neck crop) only.
- History also has a first result at chance, 0.46 on 6 fights (commit a01eac5), and ViT-B-16 at 0.70 (no gain).
- At 58 fights "past few seconds" adds almost nothing: 0.788 frame-only vs 0.793 with context
  (learning/scripts/check_detector.py, run 2026-12-03). reports/attempt_detector_v2_output.txt is from 41 fights.
- The finish model is not labels only: expert cards (research/model/priors_v07.csv), AI-coach multipliers
  (research/model/run_v07_coach.py:15-16), shrinkage, then labels.

## To check before later lessons
- L3: shot type alone scored 0.69 (research/attempt_clf/angles.py, 40 fights).
- L4: who wrote the evidence cards; explore_v08.py; how many labels are found_via=random_fight.
- L6: learning curve holds test fights fixed; historical scores changed train AND test (inferred explanation).

## Preferences (2026-12-04)
- Teach the background terms before interpreting a number; a looked-up definition is not enough.
- Wants code beside the lesson with line numbers: link with data-lines, then rerun scripts/build_code.py.
- (2026-12-04) The background page's link into attempt_clf.py is very complex to read. In future lessons, don't drop
  the learner into a dense file: show only the few lines needed and explain them in plain English first (inferred
  approach). Existing pages stay unchanged unless asked.

## From the learner's session notes (2026-12-04)
- Code is hard to follow: unexplained X, y, p, te, pc/PCA. Before showing code, give a short plain-English key for each
  function and name.
- Wish: plain-English function comments in the codebase. Not done (outside learning/; needs an explicit OK).
- Still mixed up: kappa 0.37 vs the 95% range; 69% is the accuracy baseline only; 0.72 is the arm reader, not the
  detector; the arm reader's range has a script, the detector's published one does not.

## Lesson 1 critiques applied in lesson 2 (2026-12-04)
- Shorter, words defined first, two flow diagrams, warm-up on kappa / 69% / frames vs attempts, more questions.
- Four code lines shown inline with a name key; side-panel links kept.

## For lesson 3
- CLIP preprocessing centre-crops to 224x224, so wide fighter crops lose their ends (checked 2026-12-04).

## Learner (2026-12-04, lesson 2)
- Wants the big picture checked as well as the parts.
- Ideas, not ticketed: pipeline demo on a real fight (footage stays local); head-focused crop experiment.

## Arm reader timing (2026-12-04)
- Score = mean of seconds 1-4; truth = label at second 2. Say "reads the early arm position". No written reason for 1-4.
- Learner: fine to keep if 1-4 s is sound (not yet tested). Issue 16 open.
- Labels: 4 over-to-under, 7 under-to-over, of 119 attempts.

## Lesson 3 feedback (2026-12-05)
- Felt vague and too short (~10 min; lessons 1 and 2 took ~30 and were stronger). "Shorter pages" went too far.
- Next time: one concrete worked example per idea and say what each check does and does not rule out.
- Mixed up in notes: 0.75 (the detector at 40 fights) called "text-to-detection"; 32% is the share of alerts touching an
  attempt; 6 of 58 below guessing does not mean the rest are "correct". Explain-back for lesson 3 still pending.

## Lesson 4 written (2026-12-05), explain-back pending
- Fine-tune's effect on 0.79 and 0.72 is unmeasured. Crop vs whole frame: 0.70 vs 0.66 on 19 fights (commit 9ae9456).

## Lesson 5 written (2026-12-05), explain-back pending
- Checked: finish % and HP take typed positions only (demo: labels; app: keys). In the app the detector starts/ends attempts by default (index.html 246-250). No random_fight rows (116 usable RNC rows).
- tools/app/model.json is fitted on 73 attempts; demo.py refits on current labels. demo.py docstring is stale.
- HP push display rule is in demo.py, not found in the app.

## Lessons 6 and 7 (2026-12-05)
- Written ahead at the learner's request; not taken. Still explain back each in order, lesson 5 first.
- Community for lesson 7 not chosen (ask the learner whether they want one).

## Voice explain-back, lessons 4-6 (2026-12-06), corrections given
- Solid: goal (data-driven check of what makes an RNC finish), skeletons failed on tangled bodies, ROC-AUC as pair ranking, flat learning curve, shot-type shortcut, new-fight test as clean exam.
- Mixed up: (1) 0.46 to 0.79 is NOT steady progress because each row used a different set of test fights (6, 19, 29, 40, 58), not because attempts jumped 70 to 120. (2) 0.72 is ROC-AUC, not "percent of time it works"; it is optimistic because settings were tuned after seeing a weaker result on the same attempts, not because the range is wide. kappa: 0 = chance level, 1 = perfect. (3) Pre-registration = writing the guesses down BEFORE labeling so they can't be bent afterwards; it is not a fake attempt or weights. The 85% figure-four belongs to the finish model's expert cards. (4) Finish model = expert cards + AI-coach multipliers + shrinkage + labels, not one paper; HP = blood to the brain ("consciousness" in code), not air. "9 seconds" not verified by me.
- Skeleton act: pose model still supplies person boxes and head points; what was dropped is using skeletons to read positions. Referee filtering is only in the arm reader's neck crops, not the detector.
- Overclaim to avoid: "body triangle doesn't matter" -> "no detectable per-attempt effect with this data" (labels-only ranges include no effect).
- Owner dropped attacker fatigue from v0.8 himself (commit e63e44e); not a background-session change.
