# Choke-on light: a wrist-near-neck pose cue (plan written 2026-12-08, before any scoring)

Question: does a pose cue (one fighter's wrist or forearm close to the other fighter's neck) add to the CLIP "choke on" light of Part 3 (`reports/clip_choke_start.md`)? Skeletons are saved once (`research/attempt_clf/save_crop_poses.py`, `data/attempt_clf/choke_light/pose/<clip>.npz`, local only, derived data, no footage) so the tighter-crop session can reuse them.

## Skeletons
- Model `models/rncv_pose_v1.onnx` (score >= 0.25, NMS 0.65), referee dropped (`src/referee.py`, threshold 0.6), up to 2 fighters kept by the same overlap rule as `tools/save_neck_crops.py`.
- One skeleton set per crop time in `data/crops/*/index.csv` (attempt windows, 4/s) and `data/crops_neg/*/index.csv` (no-choke, 1/s). A crop whose exact frame cannot be matched (within 0.02 s) is stored as "not found" and treated as missing, like a frame with no fighters.

## Per-frame features (fixed now)
A keypoint counts as **confident** if its score > 0.3. Distances are in **torso lengths** of the defender (mid-shoulders to mid-hips; if hips are not confident, 1.5 x shoulder width; if neither, missing). The **neck zone** of fighter B = the segment from B's mid-shoulders to B's nose (if the nose is not confident, the mid-shoulders point alone). Fighter A = candidate attacker, B = defender; both orderings are computed and the ordering with the smaller forearm-to-neck distance is kept ("max over attacker choice").
1. `d_wrist_neck`: smaller of A's two wrist-to-neck-zone distances.
2. `d_wrist2_neck`: the larger of the two (both arms in?).
3. `d_elbow_neck`: smaller of A's two elbow-to-neck-zone distances.
4. `d_forearm_neck`: smallest distance from 5 evenly spaced points along A's forearm (elbow-wrist, needs both confident) to the neck zone.
5. `d_wrist_nose`: smaller of A's wrist-to-B's-nose distances.
6. `conf`: mean score of the keypoints used (A's wrists and elbows, B's shoulders and nose).
7. `n_fighters` (0, 1, 2).
- **Missing values:** a distance with no confident keypoints is set to **3.0** (all distances clipped to [0, 3]) and its own indicator `miss_*` = 1 is added (one indicator for "no wrist/forearm usable", one for "no neck usable"); frames with fewer than 2 fighters get all distances 3.0 and the indicators = 1. Never silently 0.
- **Near-neck rule (fixed):** `near` = min(`d_forearm_neck`, `d_wrist_neck`) <= **0.5** torso lengths. The 0.5 is a guess made now; it is not tuned.

## Same harness as Part 3 (copied, not edited)
Leave-one-fight-out (LOFO), frames/labels as Part 3, 1-s grid, trailing 3-s mean of the score, cutoff set on training fights only (level lighting 70% of training choke seconds; second cutoff at 90% for the two-cutoff turn-off), 2-s minimum run for alarms and catches. Metrics: ROC-AUC, hard AUC (back-flagged no-choke + 2 s before), false alarms per minute, attempts caught. Logistic regression: `C=0.1`, balanced classes, standardised features, as Part 3.

## Variants (fixed now)
- **(a1) Pose alone, fixed rule:** score = -min(`d_forearm_neck`, `d_wrist_neck`) (no training).
- **(a2) Pose alone, logistic regression** on all pose features + indicators.
- **(b) CLIP alone (reference):** ViT-B-16, mirrored training crops, two cutoffs, 2-s minimum (the Part 3 post-hoc best; re-run here to check it reproduces 0.80 / 0.73 / 1.1 / 59%). Its choice was made after seeing results, so it is optimistic; all variants below use the same CLIP score.
- **(c) CLIP + pose, stacked:** logistic regression on [CLIP score, pose features]. To keep the CLIP score honest on the training fights, it is the out-of-fold score from a 5-fold fight-grouped inner CV inside each training set (the held-out fight uses the CLIP model trained on all training fights). Same two cutoffs and 2-s minimum.
- **(d) Gate:** lit only if CLIP is lit **and** `near` was true in the trailing 3 s (same gate mechanics as the failed back gate).
- Not allowed: changing the 0.5, the features or the settings after seeing results. Anything extra I try afterwards is marked **post-hoc**.

## Also reported (diagnostic, not a pass/fail)
During choke frames (and the 2 s before, and no-choke footage): share of frames with 2 fighters found; both fighters with a confident neck zone; at least one confident wrist on the candidate attacker; both wrists confident; `near` true. This is probably the limiting factor.

## Amendment (2026-12-08, before any scoring)
To save CPU time (owner: "cut frames regardless"), the pose job was thinned partway through: it poses about 1 attempt frame per second (>= 0.9 s apart) and 1 no-choke frame every 2 s (>= 1.9 s apart); the rest are stored as "not posed". The 14 clips saved before this keep every frame, but the same thinning rule is applied to them at scoring time, so all clips are treated alike.
- **All variants (a)-(d), the CLIP reference included, are scored only on these posed frames.** CLIP is re-trained on this subset, so its numbers can differ from Part 3. The CLIP reference is also run once on all frames, as a check that Part 3 reproduces.
- Because no-choke frames are now 2 s apart, a lit run may bridge gaps up to **2.5 s** (Part 3: 1.5 s). The 2-s minimum is unchanged: on no-choke footage, two lit frames in a row already make an alarm, while a choke needs three lit 1-s frames. This tilts the comparison slightly against the light (more alarms) and slightly in favour of catches (one missing second no longer breaks a run). It applies to every variant equally.
- The choke-on light is already frozen for the new-fight test (`research/attempt_clf/choke_light_freeze.json`, Part 3 recipe). Anything found here can only become a later version 2, not part of that test.
- **Left out:** every clip in the `phase3_labels/NEW_TEST_FIGHTS.md` table (the clean new-fight test, issue #22), read from that file at run time, plus any clip without cached Part 3 CLIP features (`oliveira_chandler2_ufc309`). None of the new-fight test clips are in the Part 3 CLIP cache, and none were scored in the smoke test on the first 14 clips (its output was deleted).

## Results (2026-12-09)

Run: `research/attempt_clf/choke_light_posecue.py` (clip venv, BelowNormal, about 3 min). Summary: `data/attempt_clf/choke_light/posecue_summary.json` (local). Left out: `oliveira_chandler2_ufc309`, `q34_hernandez_kopylov`, `q35_rakhmonov_thompson`, `q99_costa_durden` (new-fight test or not in the cache). 91 attempts. The posed subset has 924 choke frames, 172 frames from the 2 s before a start and 4,545 no-choke frames (76 min).

**Check:** the CLIP reference on all frames reproduces Part 3: ROC-AUC 0.80, hard AUC 0.73, 1.10 false alarms/min, 58% caught (Part 3: 0.80 / 0.73 / 1.12 / 59%).

### How often the pose model sees what the cue needs (share of posed frames)

| Frames | 2 fighters found | Defender's neck usable | Attacker wrist or forearm usable | Both wrists found | Arm near neck (rule) |
|---|---|---|---|---|---|
| Choke (after start) | 38% | 37% | 37% | 34% | **21%** |
| 2 s before start | 32% | 32% | 32% | 31% | 19% |
| No-choke footage | 37% | 37% | 37% | 36% | **24%** |

### Light results (posed subset; same harness, cutoffs from training fights)

| Variant | ROC-AUC | Hard AUC | False alarms / min | Attempts caught | Cutoff lighting 50% of training chokes: FA/min, caught | 90%: FA/min, caught |
|---|---|---|---|---|---|---|
| (a1) Pose rule alone | 0.49 | 0.31 | 7.99 | 74% | 7.74, 68% | 7.99, 74% |
| (a2) Pose logistic regression alone | 0.52 | 0.64 | 7.50 | 82% | 5.73, 68% | 8.15, 86% |
| **(b) CLIP alone (reference)** | **0.78** | **0.74** | **1.73** | **46%** | 1.06, 37% | 3.02, 62% |
| (c) CLIP + pose, stacked | 0.78 | **0.76** | 3.62 | 81% | 2.57, 69% | 5.14, 89% |
| (d) CLIP lit and arm near neck | 0.78 | 0.74 | 0.85 | 26% | 0.57, 19% | 1.21, 33% |

(Variant (d) uses the same score as (b), so its AUCs are the same; only the gate changes the light.)

### Honest read
- 🔴 **The pose model is the limit.** It finds both fighters in only 38% of choke frames, no more often than in ordinary footage (37%). In a choke pile the two bodies usually merge into one detection or lose their arms. So for about 6 in 10 choke seconds the cue has nothing to measure.
- 🔴 **The wrist-near-neck cue alone is at chance.** It fires slightly *less* in chokes (21%) than in no-choke footage (24%). Hard AUC 0.31 means it fires *more* in the 2 s before a choke and in back-control-without-choke frames than in chokes, plausibly hand fighting near the neck. Its very high false-alarm counts (7.5-8/min) mostly come from ties: most frames have the same "missing" score.
- 🔴 **As a gate it fails, like the back gate in Part 3.** False alarms halve (1.73 → 0.85/min), but catches drop from 46% to 26%.
- 🟡 **Stacked (c): at most a small gain, not proven.** Hard AUC rises 0.74 → 0.76 and ROC-AUC is unchanged. Its fixed cutoff lands at a different point (3.6 false alarms/min, 81% caught), so the fixed-cutoff row is not a like-for-like win. *Post-hoc comparison at matched false alarms:* (c) at the 50% cutoff gives 2.57/min and 69% caught; (b) at the 90% cutoff gives 3.02/min and 62% caught. That is slightly better on both, but it is read off the trade-off table after seeing the results, with no confidence interval, on 91 attempts. Treat it as noise until shown on new fights.
- 🟡 **Thinned frames cost the CLIP light something on its own:** on the posed subset (no-choke every 2 s, lit runs bridging 2.5 s), CLIP alone gets 1.73 false alarms/min and 46% caught, against 1.10 and 58% on all frames. Compare variants only within the posed subset.

### Bottom line
The pose cue does not make the "choke on" light better in any clear way. The pose model sees both fighters' arms and neck in only about a third of choke frames, and when it does, an arm near the neck is not choke-specific. The frozen Part 3 light stays as it is. *Possible later version 2 (post-hoc idea, not tested):* tight crop A (`reports/choke_light_tightcrop.md`) plus the stacked pose features. A better route to the cue is likely a pose model that keeps both fighters apart in a pile, which this one does not.
