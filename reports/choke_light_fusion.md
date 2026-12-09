# "Choke on" light: CLIP score + attempt detector fused (plan written 2026-12-08, before running)

Question: does adding the existing attempt detector's score to the CLIP "choke on" light (`reports/clip_choke_start.md`, Part 3) make the light better? Script: `research/attempt_clf/choke_light_fusion.py` (a copy of the Part 3 harness; the original is not edited). Crops, features and scores stay on the laptop.

## Inputs (checked before writing this plan)
- **CLIP score**: the Part 3 best combination (ViT-B-16 features, mirrored training crops), leave-one-fight-out (LOFO: trained on every other fight, scored on this one).
- **Detector score**: `data/mvp/<clip>_det.npz` (`t`, `p`, 2 frames/s). All 42 clips in `data/crops/` have one. These caches were made by `tools/mvp/detector_live.py`, which trains detector v2 on every fight **except** the scored one (LOFO). Checked for one clip (q12): re-fitting gives the cached score exactly; the script re-checks every clip.
- Detector score for a crop = value at the nearest detector time if within 0.5 s, else linear interpolation.
- **Coverage gap**: in 4 clips (charles_dustin, charles_gaethje, ddp_adesanya, khabib_dustin) 28-47 crops each lie outside the detector's time range. Crops more than 0.5 s outside it are dropped from all fusion rows (counts reported).
- **Small look-ahead in the detector score**: the cached score is a centred 5-frame (~2 s) average, so it uses ~1 s of future frames. The light itself uses only past frames. Detector and fusion rows therefore get a small unfair head start; one extra row uses a past-only detector score to show its size.

## Same harness rules as Part 3
1-s grid, mean of the trailing 3 s, two cutoffs (turn on at the level lighting 70% of training choke seconds, off below the level lighting 90%), 2-second minimum for an alarm. Attempt caught = a lit run of at least 2 s inside the attempt. False alarm = a lit run of no-choke seconds, per minute of no-choke footage. Frame ROC-AUC (all negatives) and hard AUC (back-flagged no-choke + 2 s before a start).

**One change from Part 3, fixed now:** cutoffs, rank scales and the fusion regression for test fight g are fitted on the **other fights' out-of-fold scores** (each fight scored by a model that did not see it), not on in-sample training scores. In-sample scores would favour whichever part overfits more. Caveat: those other fights' scores came from models that saw fight g, which adds slight optimism, but only through 2-3 fitted numbers.

## Variants (all settings fixed now)
- **0. Reference check**: Part 3 best combination, Part 3 rules (in-sample cutoffs), all frames. Must land near ROC-AUC 0.80, hard 0.73, 1.1 false alarms/min, 59% caught, or the copy is wrong.
- **a0.** (a) on the fusion subset with Part 3 in-sample cutoffs: shows how much moves from the subset and cutoff rule alone.
- **a. CLIP alone** (reference), out-of-fold cutoffs, fusion subset.
- **b. Detector alone**: detector score through the same light.
- **c. Average of ranks**: each score turned into its 0-1 rank among the training fights' frame scores, then averaged.
- **d. Logistic regression** on [CLIP score, detector score], fit on training fights' frames (choke vs not, balanced classes); score = its output.
- **e. Both on**: each score gets its own trailing 3-s smoothing and its own two cutoffs; light = both on; the 2-s minimum applies to the combined runs. AUC for (e) = the smaller of the two training ranks.
- **Sensitivity**: (b) and (d) with a past-only detector score (raw detector probabilities, trailing 5-frame mean instead of centred).
- Trade-off column for every row: on-cutoff lighting 90% of training choke seconds.

No pass/fail bar. Results are compared with the reference (1.1 false alarms/min, 59% caught) and the detector alone. Not allowed: changing these settings after seeing results; dropping fights. Anything added after the results is marked post-hoc.

## Results (2026-12-08)

Checks passed: the re-fitted LOFO detector matches all 42 cached score files exactly (max difference 0), and each clip's detector fight id matches the harness. Row 0 reproduces Part 3 exactly (0.80 / 0.73 / 1.12 / 59%). Dropped for the coverage gap: 75 choke, 4 "2 s before" and 58 no-choke crops (1 attempt lost: 90 attempts, 144 min of no-choke footage left).

| Variant | ROC-AUC | Hard AUC | False alarms / min | Attempts caught | On-cutoff lighting 90% of training chokes: FA/min, caught | *On-cutoff lighting 50% (added after results)* |
|---|---|---|---|---|---|---|
| 0. Reference check (Part 3 rules, all frames) | 0.80 | 0.73 | 1.12 | 59% | 1.94, 73% | 0.70, 43% |
| a0. CLIP alone, Part 3 in-sample cutoffs, subset | 0.81 | 0.74 | 1.08 | 56% | 1.86, 72% | 0.69, 42% |
| a. CLIP alone (reference, out-of-fold cutoffs) | 0.81 | 0.74 | 1.88 | 73% | 2.70, 82% | 1.36, 67% |
| b. Detector alone | 0.80 | 0.72 | 1.52 | 73% | 2.10, 80% | 1.13, 66% |
| c. Average of ranks | **0.84** | **0.77** | 1.52 | 71% | 2.09, 79% | 1.11, 62% |
| d. Logistic regression | **0.84** | **0.77** | **1.47** | 71% | 2.04, 78% | 1.09, 62% |
| e. Both on | 0.82 | 0.75 | 1.47 | 66% | 2.17, 76% | 0.97, 58% |
| sens. b, past-only detector | 0.79 | 0.71 | 1.66 | 71% | 2.18, 82% | 1.20, 64% |
| sens. d, past-only detector | 0.83 | 0.76 | 1.44 | 71% | 2.04, 78% | 1.10, 63% |

Logistic regression weights (standardized, mean over the 42 folds): CLIP 1.13, detector 0.85; stable across folds (CLIP 1.06-1.17, detector 0.78-0.92). So the two scores carry partly different information.

### Honest read
- 🔴 **Headline: the CLIP light adds frame-level signal but no light-level gain over the detector we already have.** Through the same light, the existing attempt detector alone (1.5 false alarms/min, 73% caught) already beats the CLIP light alone (1.9, 73%), and fusion only ties it (1.5, 71%).
- 🟡 **Near the reference's 1.1 false alarms/min** (50% column, added after the results; it is Part 3's own trade-off level, so nothing new was tuned): detector alone 1.13/min and 66% caught; fusion (d) 1.09 and 62%; CLIP alone 1.36 and 67%. Against the Part 3 reference (1.1, 59%), all three are a few points better. That is mostly the cutoff rule, and within noise.
- 🟡 **The cutoff rule moved every light.** With cutoffs from out-of-fold scores (fixed in the plan), the in-sample over-confidence is gone, cutoffs come out lower and the light turns on more: CLIP alone goes from 1.1 false alarms/min and 56-59% caught (Part 3 rule, rows 0 and a0) to 1.9 and 73% (row a). So rows a-e are **not directly comparable with the 1.1 / 59% reference**; compare them with each other (same rule, same frames).
- 🟢 **Fusion helps the frame scores:** ROC-AUC 0.81 -> 0.84, hard AUC 0.74 -> 0.77 (both c and d, and d with the past-only detector score: 0.83 / 0.76). That is the best score on this crop frame set (detector alone: 0.80 on the same frames). It is not comparable with the detector's project figure, which uses different frames. It comes from one run on 42 fights, and the gap is small.
- 🟡 **For the light itself, fusion beats CLIP alone but not the detector alone.** Against CLIP alone, false alarms drop 1.9 -> 1.5 per minute for about the same catches (73% -> 71%), at both cutoffs. Against the detector alone (1.5 per minute, 73%), fusion is a tie. With 90 attempts, one attempt is about 1 percentage point, so differences of 2-5 points are within noise.
- 🔴 **"Both on" (e) is the weakest fusion:** fewer catches (66%) for no fewer false alarms.
- 🟡 **Look-ahead check:** a past-only detector score costs the detector alone a little (1.52 -> 1.66 per minute, 73% -> 71%) and leaves fusion unchanged (d: 1.47 -> 1.44, 71%). On past-only scores, fusion is slightly ahead of the detector alone (1.44 vs 1.66 per minute at about the same catches). That is small and could be noise.
- ⚪ **No variant reaches** under 1 false alarm per minute with over 70% caught.

Only the 50% column was added after the results; nothing was tuned. Two caveats on all rows a-e: the other fights' scores, used for the cutoffs and fusion weights, came from models that saw the test fight (slight optimism). Also, the light's tuning choices from Part 3 (ViT-B-16, mirroring, two cutoffs, 2-s minimum) were themselves chosen post-hoc.

Raw output: `data/attempt_clf/choke_light/fusion_summary.json` (local only).
