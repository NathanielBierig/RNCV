# Choke-on light: tighter crop test (plan written 2026-12-08, before cutting any new crop)

Question: does a tighter crop on the neck and arms make the CLIP "choke on" light better? Follow-up to `reports/clip_choke_start.md` Part 3 (finding: standing footage was barely easier to rule out than back control, 0.80 vs 0.75, so the current crop may be too loose).

## Current crop (reference, "old")
Square centred on the mean of both fighters' head keypoints (nose, eyes, ears, score > 0.3); half-size = max(48 px, 0.35 x pile height, 0.8 x head spread); resized to 224 px (`tools/save_neck_crops.py`).

## Two new crops (fixed now; no later tuning)
Keypoints come from the saved skeletons (`data/attempt_clf/choke_light/pose/<clip>.npz`, COCO-17, score > 0.3 counts as seen). No new pose pass.
- **A, "neck + arms box":** collect both fighters' head points (0-4) and shoulders (5, 6). Let u = max(head spread, 40 px). Add elbows and wrists (7-10) only if they lie within 2.0 x u of the head centre (arms near the neck, not flailing legs/arms far away). Take the bounding box of all collected points; centre on its centre; half-size = 0.6 x the larger side, minimum 32 px (no pile-height term, smaller floor than 48).
- **B, "same centre, tighter":** old centre, half-size = 0.6 x the old half-size, minimum 32 px.
- **Fallback:** if the skeleton gives no head point (frame not matched, no fighter), or the new box is under 20 px, the frame's old saved crop is copied unchanged for both A and B and flagged `fallback=1` in the index (so the frame count stays equal and the number of fallbacks is reported).

## Scoring (identical to Part 3)
Leave-one-fight-out; ViT-B-16 `laion2b_s34b_b88k`, normal + mirrored features; 1-s grid; trailing-3-s smoothing; cutoffs from training fights only (lights 70% of training choke seconds; two cutoffs: on at that level, off below the 90%-level); 2-s minimum; metrics: ROC-AUC, hard AUC, false alarms/min, attempts caught (plus the 50%/90% cutoff trade-off). Reference = old crop, ViT-B-16 + mirrored + two cutoffs + 2-s minimum (= the post-hoc Part 3 combination). A plain "no extras" row is shown too. Frames missing in any variant are dropped from all, and counted. Back gate not used (it failed in Part 3), so the back flags are only used for the hard-AUC definition.

**No pass/fail bar.** Anything chosen after seeing results is marked post-hoc. Only two variants, so no real multiple-testing risk beyond that.

## Crop check (2026-12-08, before scoring, first clip `L03_allen_ridder`: 613 crops, 0 fallbacks)
Looked at 3 crops by eye (2 attempt, 1 no-choke), old vs A vs B; images not saved anywhere new.
- **A** keeps the choking arm across the neck and both gloves in frame. It is not always smaller than the old crop: when the hands are locked behind the head it widens to include them (by design: "neck + arms").
- **B** is clearly tighter: faces and forearm fill the frame; on one attempt the hands/grip were cut off.
- Note: the sibling pose pass is a fresh run, so a few frames may differ from the keypoints used for the old crops; this is why fallbacks are counted.

## Amendment (2026-12-08, before any scoring)
On the owner's order ("cut frames regardless") the shared pose pass was reduced: the remaining clips get keypoints on only ~1 frame/s of attempt crops and ~1 frame per 2 s of no-choke crops (the first 14 clips have every frame). Changes, fixed now:
- Tight crops are cut **only where keypoints exist** (`found=True`); no old crop is copied in for skipped frames, so crop types never mix. Old, A and B are scored on exactly these frames (frames missing in any variant dropped from all).
- Because no-choke frames can now be ~2 s apart, a lit run may bridge gaps up to **2.5 s** (Part 3: 1.5 s). Same rule for all three crops. The reference numbers will therefore not match Part 3 exactly; only the old-vs-A-vs-B comparison inside this report is meaningful.
- The choke-on light is already frozen for the new-fight test (`research/attempt_clf/choke_light_freeze.json`); whatever this shows can only feed a later version 2.

## Amendment 2 (2026-12-08, before any scoring)
The clips named in `phase3_labels/NEW_TEST_FIGHTS.md` (clean new-fight test; 3 of them had crops: q34, q35, q99) are excluded from cutting and scoring, so this test never sees them.
Also: frames with no Part 3 features for the old crop (e.g. `oliveira_chandler2_ufc309`) are dropped from all three crops, and counted.

## Results (2026-12-09)
Same frames for all three crops: **8,848** (1,932 choke, 380 in the 2 s before a start, 6,536 no-choke; 91 attempts, 109 min of no-choke footage). Dropped: 3,834 frames with no keypoints after the reduced pose pass, 37 with no old-crop features; clean-test clips excluded. Fallback to the old crop: 0.45% of frames. Script: `research/attempt_clf/choke_light_tightcrop.py`; numbers in `data/attempt_clf/choke_light/tightcrop_summary.json` (local).

**Reference settings** (ViT-B-16, mirrored training, two cutoffs, 2-s minimum; lights 70% of training choke seconds):

| Crop | ROC-AUC | Hard AUC | AUC vs back-control no-choke | AUC vs other no-choke | AUC vs 2 s before | False alarms / min | Attempts caught | Cutoff 50%: FA/min, caught | Cutoff 90%: FA/min, caught |
|---|---|---|---|---|---|---|---|---|---|
| Old (reference) | 0.79 | 0.71 | 0.78 | 0.80 | 0.66 | 1.41 | 54% | 0.82, 37% | 2.35, 67% |
| **A, neck + arms box** | **0.80** | 0.71 | 0.76 | **0.82** | 0.67 | 1.63 | **62%** | 1.07, 48% | 2.73, 71% |
| B, same centre, tighter | 0.78 | 0.68 | 0.77 | 0.79 | 0.61 | 1.63 | 57% | 1.02, 41% | 2.57, 73% |

Plain ViT-B-16 (no mirroring, one cutoff, no 2-s minimum), for information: old 0.78 / hard 0.71 / 2.26 FA/min / 43%; A 0.80 / 0.71 / 2.97 / 48%; B 0.77 / 0.68 / 2.64 / 49%.

The old-crop numbers differ from Part 3 (1.12 FA/min, 59%) because of the fewer, thinner frames and the 2.5-s gap rule; only the comparison inside this table is fair.

### Honest read
- 🟡 **A (neck + arms) is at best a small gain.** Overall AUC 0.79 → 0.80 and 8 more attempts in 100 caught (54% → 62%), but it also flashes more (1.41 → 1.63 false alarms a minute). At the looser cutoff (50%) A catches 48% at 1.07 FA/min where old catches 37% at 0.82, so the trade-off curve may be slightly better, but these gaps are about the size one or two fights can swing; no confidence interval was computed.
- 🔴 **The hard part did not improve.** Hard AUC is unchanged (0.71). A got better only at ruling out ordinary footage (0.80 → 0.82) and slightly *worse* at telling a choke from plain back control (0.78 → 0.76). A tighter crop does not by itself teach CLIP the difference between "on the back" and "choking".
- 🔴 **B (just zooming in) is worse** on every score (hard AUC 0.68, the 2 s before a start 0.61). Cutting away the hands and grip loses information.
- Conclusion: the loose crop was not the main limit. If anything is tried next it is A plus a pose cue (wrist near neck), not more crop tuning. The frozen light for the new-fight test is unaffected; A could only be a version-2 candidate, and its numbers here are on this same data, so it would need the clean test too.
