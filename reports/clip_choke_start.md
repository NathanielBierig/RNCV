# Can CLIP tell when the choke starts? (2026-12-07)

Question: using only the neck crops already on disk (no new footage), can CLIP separate frames **after** the labeled choke start from frames **before** it? The earlier whole-image onset model scored ROC-AUC **0.56** (`reports/attempt_detector_v2.md`, "onset_try").

Footage and crops stayed local. Nothing here goes to git or Kaggle (`data/` is git-ignored). No existing file was changed.

## Step 1. What exists (inventory, before any model)

- **Crops:** `data/crops/<clip>/<seconds>.jpg`, 224x224 square around the fighters' heads, 4 frames per second, from `tools/save_neck_crops.py`. 42 clips, **4,289 crops** in total, each with an `index.csv` (time in video seconds, row key).
- **Window per attempt:** labeled start minus 2 s to labeled end plus 1 s. So there are only **2 s (up to 8 frames) before the start** and 1 s after the end. Frames from the pose detector gaps are missing, so some attempts have fewer. The clock is the video clock, the same as `video_time_start` / `video_time_end` in `phase3_labels/labels.csv`.
- **Labels:** `labels.csv` has 119 rows (118 `rnc`, 1 `other_choke`). `LABEL_SCHEMA.md` defines "start of attempt" as the first frame where the attacker has back control **and** the choking arm is across the neck with the second hand seeking the lock. That is the choke start; `video_time_start` is its position in the clip (0.1 s precision, reviewer-placed). So **yes, labels give a choke-start time**, which is enough to say before vs after it.
- **Limits that shape the test:**
  - Only 2 s of "before" per attempt, always back control or a scramble into it (the crops were cut around labeled attempts). It is the *hard* before-vs-after question, which is the right one, but there is no "plain grappling" in the pool.
  - Windows of two nearby attempts in one clip can overlap; such frames are labeled by the rules below, never counted twice.
  - Start labels are reviewer-placed, so a label error of roughly 0.5 s blurs the boundary and caps the achievable score.
  - The crop is cut around the fighters' heads, so a camera cut to a close-up inside a window still changes the crop's look. Within-attempt scoring removes the *between-attempt* camera shortcut, not a cut at the start itself. This is flagged as a possible leak in the results.

(Exact counts of usable frames and attempts are printed by the run and filled in under Results.)

## Step 2. Success criterion (written before running anything)

**Frame labels, per attempt (start `s`, end `e`, video seconds):**
- **after** (positive): `s <= t <= e`.
- **before** (negative): `s - 2 <= t < s`, and not inside any other attempt's `[s, e]` in the same clip.
- Frames after `e` are dropped. Rows with sub_type `other_choke` are excluded.

**Primary metric:** ROC-AUC of after vs before **measured within each attempt** (score only compared against frames of the same attempt, so which camera, fight, or lighting cannot help), averaged over attempts that have at least 2 frames in each class. Scores come from **leave-one-fight-out** (grouped by `fight_id`) so the model never sees the fight it is scored on. Uncertainty is a **fight-level bootstrap** (resample fights, 2,000 draws) 95% interval.

**Decision rule (fixed now):**
- 🟢 **Works:** mean within-attempt AUC >= **0.65** and the bootstrap lower bound is **above 0.5**.
- 🟡 **Weak signal:** lower bound above 0.5 but mean under 0.65.
- 🔴 **Null:** the interval contains 0.5.
- Reference points: **0.5** = guessing; **0.56** = earlier onset model. The 0.56 was a pooled score on a different split (first 3 s of an attempt vs 1-8 s before), so it is context, not an exact like-for-like.

**Secondary (reported, not decisive):**
1. **Onset version:** only the first 3 s of the attempt (`s <= t < s + 3`) vs the 2 s before, same metric. This is closest to the 0.56 setup and to the real use ("detect the start").
2. Pooled ROC-AUC across all frames, for information only (it can be inflated by camera and fight differences; it is not used for the decision).
3. Mean score as a function of time relative to the start (does it step up near 0?).

**Variants (fixed now, no tuning on the test folds):**
- **A. Features + logistic regression:** CLIP ViT-B-32 (open_clip, `laion2b_s34b_b79k`, same weights the project already uses) image embeddings, L2-normalized, standardized inside each training fold, logistic regression with fixed `C = 0.1`, balanced class weights.
- **B. Zero-shot text prompts**, no training: the score is the CLIP similarity to the "after" prompt minus the "before" prompt (softmax over the pair). Prompt pairs fixed in advance:
  1. "a choke being applied" vs "a fighter setting up a back attack"
  2. "an arm wrapped around the opponent's neck" vs "a fighter holding the opponent's back with no arm on the neck"
  3. "a rear-naked choke being squeezed" vs "a fighter taking the back"
  
  Reported: each pair separately and their average. I will not pick the best pair afterwards; the decision uses the average of the three.

**Not allowed:** choosing C, prompts, or the window lengths after seeing results; dropping fights because they score badly.

## Results

Run: CLIP ViT-B-32 on CPU, 4,289 crops, 42 fights. Usable labels: **620 "before" frames** (89 attempts have any) and **3,373 "after" frames**. **88 of 118 attempts** qualify for the within-attempt metric (>= 2 frames in each class); the other 30 had a missing or too-short before-window (pose detector gaps, a neighbouring attempt, or the window starting at the clip start). The script is a scratch file (not in the repo); features stayed in a local temp folder.

### Within-attempt ROC-AUC (leave-one-fight-out, 88 attempts, fight-level bootstrap 95% interval)

| Variant | After vs before (primary) | First 3 s vs before (onset) | Attempts above 0.5 | Pooled (info only) |
|---|---|---|---|---|
| **A. CLIP + logistic regression** | **0.67** (0.63-0.71) | 0.62 (0.58-0.67) | 81% | 0.70 |
| B1 "choke being applied" vs "setting up back attack" | 0.59 (0.55-0.64) | 0.58 (0.53-0.63) | 65% | 0.58 |
| B2 "arm wrapped around neck" vs "no arm on neck" | 0.60 (0.55-0.65) | 0.58 (0.53-0.63) | 69% | 0.61 |
| B3 "rear-naked choke squeezed" vs "taking the back" | 0.58 (0.53-0.62) | 0.57 (0.51-0.62) | 64% | 0.56 |
| **B. zero-shot, average of 3 (the pre-set decision score)** | **0.61** (0.57-0.66) | 0.60 (0.55-0.65) | 72% | 0.61 |

### Verdict against the rule written above
- **A (trained):** mean 0.67, lower bound 0.63 -> 🟢 by the letter of the rule (>= 0.65 and above 0.5).
- **B (zero-shot):** mean 0.61, lower bound 0.57 -> 🟡 weak signal (above 0.5, under 0.65).
- Onset-only (the closest thing to "find the start"): A 0.62, B 0.60. Both 🟡.

### Why I would not call this "CLIP finds the choke start"
Average standardized score by time relative to the labeled start (A, trained model; 0 = labeled start):

| Seconds from start | -2..-1.5 | -1.5..-1 | -1..-0.5 | -0.5..0 | 0..0.5 | 0.5..1 | 1..2 | 2..3 | 3..5 | 5+ |
|---|---|---|---|---|---|---|---|---|---|---|
| Score (A) | -0.55 | -0.47 | -0.39 | -0.40 | **-0.39** | -0.17 | 0.01 | 0.10 | 0.03 | 0.16 |
| Score (B avg) | -0.51 | -0.30 | -0.38 | -0.19 | 0.01 | -0.11 | 0.02 | 0.07 | -0.05 | 0.11 |

- 🟡 The score climbs slowly across the whole window. There is **no step at 0**: frames from 0-0.5 s after the start still look like "before" (-0.39 vs -0.40). The rise happens roughly 0.5-2 s *after* the labeled start. So the model recognizes "later in the exchange" (a settled choke vs the scramble into it) better than "the moment the arm goes across". That is why 0.67 on after-vs-before drops to 0.62 when only the first 3 s count.
- 🟡 Possible shortcuts I did not rule out: the crop is sized from the fighters' heads, so crop tightness and zoom can change as the choke settles; and a camera cut at the start would also move the picture. Neither was tested here.
- 🟡 The start label is reviewer-placed (about +/-0.5 s); a label lag could produce the same late rise. A start-time re-check on a few attempts would tell.
- 🟡 Not like-for-like with the old 0.56 (different split and pooled score), but the pooled numbers here (0.61-0.70) are above it, and trained CLIP on neck crops beats whole-image features on this question.
- 🔴 The zero-shot prompts (what the owner could use with no training) are weak: 0.61, and each prompt alone is 0.58-0.60.
- 🔴 Only 2 s of "before" exists, so there is no test on ordinary grappling, and nothing here fixes the detector's false alarms.

## Bottom line
CLIP on neck crops carries a **real but modest** "after vs before the labeled start" signal (0.67 trained, 0.61 zero-shot, intervals above 0.5). It is **not a start-time detector**: the score has no jump at the labeled start and only 0.62 on the first 3 s. Not a null result, but not usable for timing yet.

**Suggested next step:** check whether the late rise is real or a label lag/crop-size artifact (control for crop size, and re-time the start on ~10 attempts), before building anything on it.

---

# Part 2: a "choke on" light, tested against no-choke footage (2026-12-07)

The owner asked for a simple "is the choke on?" indicator, like the back and arm detectors, that does not need to place the start. Part 1 had no ordinary footage as "no choke", so this part adds it.

## What was added (inventory)
- All 42 clips with crops are still on disk, all full fights or full rounds (the missing ones are compilations or deleted). About 8 hours of video in total.
- `seconds_to_lock` (how long back control came before the choke) is filled on only ~8 attempts, too few to use. Instead, back control is flagged with the existing geometry rule `src/back_rule.py` (default thresholds, no training) on the same skeletons the crop script already computes.
- New negatives come from the **watched stretch** of each clip, the same rule the attempt detector uses (`research/attempt_clf/attempt_clf.py`): from 120 s before the first labeled attempt to 30 s after the last. Inside it, every RNC attempt is labeled, so any frame outside the attempts is "no choke". Sampled at **1 frame per second**, same crop method as `tools/save_neck_crops.py`, saved locally to `data/crops_neg/` (git-ignored, never uploaded) by a new script `research/attempt_clf/save_nochoke_crops.py`.

## Success criterion (written before extracting or running anything)
**Frames:**
- **choke on** (positive): the existing crops inside a labeled attempt (`start <= t <= end`).
- **no choke** (negative): new crops from the watched stretch, at least 3 s from any attempt (start - 3 to end + 3 excluded, to stay clear of label error). Also the Part 1 "2 s before the start" crops, reported as their own group.

**Primary:** frame ROC-AUC, choke on vs no choke, **leave-one-fight-out**, CLIP ViT-B-32 features + logistic regression (same fixed settings as Part 1: C = 0.1, balanced class weights). Fight-level bootstrap 95% interval.
- 🟢 **Works:** AUC >= **0.80** with the lower bound >= 0.75, **and** the hard-negative AUC (below) >= 0.70.
- 🟡 **Promising:** AUC >= 0.80 but the hard-negative AUC under 0.70 (it mostly learned "standing vs ground").
- 🔴 **Not yet:** AUC under 0.80.

**Hard negatives (decisive part of the rule above):** AUC of choke on vs no-choke frames that the back rule flags as back control, plus the 2 s before-start frames. This is the honest test: does it see the choke, or just "one fighter behind the other"?

**As a light (reported, target from the detector report):** score smoothed over ~3 s; threshold picked on the training folds only, to light up on 70% of training "choke on" frames. On the held-out fight: false alarms per minute of no-choke footage (an alarm = a run of lit no-choke frames; target <= **0.2/min**) and the share of attempts that get at least 2 s lit (target >= 80%).

**Also reported:** zero-shot prompt average (Part 1 prompts, no training) on the same frames; AUC split by negative type (standing/other vs back-flagged vs before-start).

**Not allowed:** changing C, prompts, thresholds, the 3 s buffer or the stretch rule after seeing results; dropping fights.

## Part 2 results (2026-12-07)

Data: **3,373 "choke on" frames** (92 attempts) vs **8,689 new no-choke frames** (about 145 minutes from 42 fights; 457 of them flagged as back control by the geometry rule) plus the 620 frames from the 2 s before each start. Same fixed settings as written above; nothing was tuned after seeing results. The extraction ran at about 40 crops a minute (with a 3.4 h pause while the laptop slept).

### ROC-AUC, choke on vs no choke (leave-one-fight-out)

| Negatives | A. CLIP + logistic regression | B. zero-shot prompts (avg of 3) |
|---|---|---|
| **All no-choke (footage + 2 s before)** (primary) | **0.79** (0.74-0.82) | 0.69 (0.64-0.74) |
| No-choke footage only | 0.80 | 0.69 |
| no-choke, not back-flagged (standing, guard, etc.) | 0.80 | 0.69 |
| back-flagged no-choke only | 0.75 | 0.63 |
| 2 s before the start only | 0.66 | 0.61 |
| **Hard: back-flagged + 2 s before** (decisive) | **0.70** (0.66-0.74) | 0.62 (0.56-0.67) |

### As a light (A, 3 s smoothing, threshold set on the training fights)

| | Result | Target |
|---|---|---|
| False alarms per minute of no-choke footage | **2.0** | <= 0.2 |
| Attempts lit for at least 2 s | **40%** | >= 80% |

### Verdict against the rule written before the run
- 🔴 **Not yet.** The primary AUC is 0.79 (interval 0.74-0.82): just under the 0.80 bar, and the lower bound is under 0.75. The hard-negative AUC is right at the 0.70 line (0.66-0.74).
- 🔴 **As a light it is far off.** About 2 false alarms a minute, 10 times the target, while catching only 40% of attempts. Showing it in the demo now would mostly flash at the wrong time.
- 🟡 **There is real signal.** Adding ordinary footage raised the trained score from 0.67 (Part 1) to 0.79, and it still beats the zero-shot prompts clearly (0.69). Zero-shot alone is not usable.
- 🟡 **Surprise:** standing and other ground positions are *not* much easier than back control (0.80 vs 0.75). The neck crop seems too loose or too noisy for the model to tell even "standing" apart reliably, so the crop, not only the lack of hard negatives, limits it.
- 🟡 **The threshold does not transfer between fights.** Set to light 70% of choke frames in the training fights, it lights only 40% of attempts in the held-out fight. Scores shift from fight to fight (camera, lighting), so one fixed threshold doesn't hold.
- Caveats: the back-flag rule is a simple geometry rule (only 5% of no-choke frames flagged), and "no choke" assumes every RNC attempt in the watched stretch was labeled.

## Bottom line (Parts 1 and 2)
CLIP on neck crops can tell "choke on" from ordinary footage moderately well (0.79), but not well enough for an on-screen light: too many false alarms and missed attempts. The crops (8,689 no-choke, 4,289 attempt) now exist locally, so further tests cost minutes, not hours.

**Suggested next step:** combine this score with the existing back detector and arm reader (light only when back control is detected *and* the CLIP score is high) and smooth over longer stretches; re-test with the same rule. If that still misses the bar, the limit is the crop or CLIP itself, not the data.

---

# Part 3: re-test with fixes (plan written 2026-12-07, before running)

Correction: the 0.80 "bar" in Part 2 was my choice (borrowed from the attempt detector's milestone), not the owner's. 0.79 ties the project's best frame score (attempt detector 0.79). Part 3 has **no pass/fail bar**. It reports progress against the Part 2 light (2.0 false alarms/min, 40% of attempts caught) and the attempt detector (0.7-1.0 false alarms/min).

## Same harness for every variant (fixed now)
- Frames, labels and leave-one-fight-out exactly as Part 2. Frame ROC-AUC (all negatives) and hard ROC-AUC (back-flagged + 2 s before) as before.
- **Light timeline on a 1 frame/s grid** for every frame type (attempt crops are 4/s, so they are thinned to 1/s; this stops the smoothing from favouring the attempt frames). Smoothing = mean of the trailing 3 s.
- **Cutoff set on the training fights only**: the level that lights 70% of the training fights' choke seconds (training scores, same smoothing). The baseline is re-run in this harness, so its numbers can differ a little from Part 2.
- **Attempt caught** = lit for a continuous run of at least 2 s inside the attempt. **False alarm** = a run of lit no-choke seconds; false alarms per minute of no-choke footage.
- A trade-off table at three training-set cutoffs (lighting 50%, 70%, 90% of training choke seconds), for information.

## Fixes (each alone vs the baseline, then all together)
Light fixes:
1. **2-second minimum** (owner's idea): only lit runs lasting 2 s or more count as alarms.
2. **Back-detector gate**: lit only if `src/back_rule.py` flagged back control in the trailing 3 s. Needs the pose model re-run on the attempt frames (new script `research/attempt_clf/flag_back_attempts.py`, flags saved in `data/crops_back/`, local only).
3. **Two cutoffs**: turns on at the normal cutoff, turns off only below the level that lights 90% of training choke seconds.
4. **Per-fight cutoff**: each score minus the median of that clip's earlier scores (past only, so it works live).

Score fixes:
5. **Short memory**: features = this frame + the frames 1 s and 2 s earlier (1-s grid, so frame density can't leak the label).
6. **Mirrored crops**: train on each crop and its left-right flip; score = average of both.
7. **Bigger CLIP**: ViT-B-16 (`laion2b_s34b_b88k`, already downloaded) instead of ViT-B-32.
8. **Hard cases weighted x3**: back-flagged no-choke frames and the 2 s before each start.

Not allowed: tuning any of these settings after seeing results; dropping fights.

## Part 3 results (2026-12-08)

Back flags for the attempt frames: 4,261 of 4,289 matched. **The back rule flags only 7.6% of choke frames**, about the same as no-choke footage (5.3%) and the 2 s before (6.6%). The geometry rule rarely fires when the fighters are piled up in a choke, so as a gate it can only block real chokes. 91 attempts, 145 minutes of no-choke footage.

| Variant | ROC-AUC | Hard AUC | False alarms / min | Attempts caught | Cutoff lighting 90% of training chokes: FA/min, caught |
|---|---|---|---|---|---|
| Baseline (Part 2 model, new harness) | 0.79 | 0.70 | 2.10 | 40% | 3.67, 67% |
| **1. 2-second minimum** | 0.79 | 0.70 | **0.82** | 40% | 1.73, 67% |
| 2. Back gate | 0.79 | 0.70 | 0.44 | **8%** | 0.97, 16% |
| 3. Two cutoffs | 0.79 | 0.70 | 1.83 | **48%** | 3.67, 67% |
| 4. Per-fight cutoff | 0.79 | 0.70 | 3.25 | 53% | 5.92, 77% |
| 5. Short memory | 0.78 | 0.68 | 1.69 | 39% | 2.92, 57% |
| 6. Mirrored crops | **0.80** | **0.72** | 1.95 | 39% | 3.58, 71% |
| 7. ViT-B-16 | **0.79** | **0.72** | 2.09 | 42% | 4.14, 73% |
| 8. Hard cases x3 | 0.79 | 0.70 | 2.23 | 41% | 3.90, 67% |
| All 8 combined (pre-planned) | 0.78 | 0.70 | 0.47 | 18% | 0.75, 23% |
| *Post-hoc: 1 + 3 + 6 + 7 (no gate)* | *0.80* | *0.73* | *1.12* | *59%* | *1.94, 73%* |

The last row was **chosen after seeing the results** (the four fixes that helped), so it is optimistic and needs a fresh check on new fights before it is trusted.

### Honest read
- 🟢 **The 2-second minimum (owner's idea) is the biggest single win:** false alarms 2.1 -> 0.8 per minute, with no loss of catches. Most false alarms are short flickers.
- 🟢 **Mirrored crops and ViT-B-16 help a little** (hard-case AUC 0.70 -> 0.72 each). The two cutoffs catch more attempts (40% -> 48%).
- 🔴 **The back gate fails:** catches drop to 8%. The back rule doesn't recognise back control in choke piles. It also dragged the pre-planned "all 8" combination down to 18% caught.
- 🔴 **Per-fight cutoff and short memory hurt.** The per-fight median is pulled around by how much of each clip is attempt footage; memory adds noise.
- 🟡 **Best honest combination (post-hoc):** about **1.1 false alarms a minute and 59% of attempts caught**, close to the attempt detector's 0.7-1.0 false alarms a minute. It is a usable *rough* indicator for a demo, not a reliable one.
- 🟡 **No variant gets both** under 0.5 false alarms a minute and over 70% caught. The trade-off column shows you can buy catches only with more false alarms.

## Where this leaves the "choke on" light
A rough light is possible now (post-hoc settings: ViT-B-16, mirrored training, two cutoffs, 2-second minimum). It would catch about 6 in 10 attempts and flash about once a minute in ordinary footage. Getting much better likely needs a tighter crop on the neck and arms or a pose cue (attacker's wrist near the defender's neck), which means processing footage again, not more fixes on these crops.
