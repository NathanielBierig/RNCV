# Opponent-flattened reader: cheap improvement tries before the freeze (2026-12-08)

Issue 22, step 0, for the reader in issue 21. **Training fights only:** the 60 fights in
`research/attempt_clf/flattened_frozen_fights.txt`. The 7 clips in `phase3_labels/NEW_TEST_FIGHTS.md` are dropped by
name, and every fight outside the frozen list is left out. No new-fight score was computed or looked at.
Script: `research/attempt_clf/flattened_variants.py` (new). It imports `arm_reader.py` and `clip_details_try.py` and
edits neither. It uses only saved features, with no new model pass, and ran at BelowNormal priority in a few minutes.

## Selection rule (written before any variant ran)

- The baseline is frozen **unchanged** unless a variant beats it by **≥ 0.05 κ** and its ROC-AUC 95% range stays
  above 0.50. On a tie, the simpler version wins.
- Six variants. The best of six cross-validated scores on the same attempts is optimistic, so a paired fight-bootstrap
  share is shown: P(gain > 0) = the share of 2,000 fight resamples where the variant beats the baseline. Near 50% = noise.

## Results (cross-validated, held out by fight joined with attacker, as in the frozen recipe)

| Variant | Attempts / fights | ROC-AUC (95% range) | κ | κ vs baseline | P(AUC gain > 0) | P(κ gain > 0) |
|---|---|---|---|---|---|---|
| **V0 baseline** (frozen recipe: CLIP ViT-B-32 fighter crop, 2 fps, mean over s 1–4, C = 0.1) | 114 / 60 (48 flat) | **0.73** (0.60 to 0.85) | **0.37** | – | – | – |
| V1 window 0–4 s | 114 / 60 | 0.74 (0.62 to 0.85) | 0.35 | −0.02 | 75% | 34% |
| V2 window 1–6 s | 114 / 60 | 0.71 (0.58 to 0.83) | 0.34 | −0.03 | 9% | 26% |
| V3 whole attempt (0 s to end) | 115 / 60 | 0.67 (0.52 to 0.79) | 0.22 | −0.15 | 0% | 2% |
| V4 median instead of mean, s 1–4 | 114 / 60 | 0.72 (0.58 to 0.83) | 0.36 | −0.02 | 7% | 32% |
| V5 C = 0.03 (stronger regularization) | 114 / 60 | 0.72 (0.59 to 0.84) | 0.34 | −0.03 | 6% | 27% |
| V6 C = 1 (weaker regularization) | 114 / 60 | 0.73 (0.60 to 0.84) | 0.35 | −0.02 | 38% | 33% |

Side check, not a candidate (whole-frame features exist for only 42 clips):

| Input, same 42-clip subset | Attempts / fights | ROC-AUC (95% range) | κ |
|---|---|---|---|
| Fighter crop alone | 88 / 42 | 0.81 (0.69 to 0.91) | 0.50 |
| Fighter crop + whole frame joined | 87 / 41 | 0.78 (0.65 to 0.90) | 0.42 (−0.07; P(gain) 17%) |

**Read:**
- 🔴 **No variant passes the rule.** Every κ change is −0.02 or worse. The only higher ROC-AUC, V1 (0.74, +0.01), wins in
  75% of resamples, which is mostly noise, and its κ is lower.
- Longer windows hurt (V2, V3): later in the attempt the position changes, and the label is the value at 2 s.
- C barely matters: the result is not on a knife-edge of regularization.
- Adding the whole frame to the crop makes it slightly worse, not better: extra scene information doesn't help.
  This doesn't settle the camera-angle question from issue 21.

**Baseline drift, explained:** ROC-AUC matches the first run exactly (0.73, 114 / 60 / 48). κ is 0.37 instead of 0.34
because one frozen attempt was re-timed after that run: the Pantoja–Asakura round 2 start moved from 104.0 s to
105.8 s on the round clock (uncommitted in `labels.csv`). Checked: with that one start put back in memory, the same
script gives 0.73 / κ 0.34 again. κ at a fixed 0.5 cutoff moves with small shifts like this. The 0.34 in
issue 21 stays the dated record. The clean test (`--new`) will train on the current labels.

## Not tried (declined by the owner, 2026-12-08)

- ⚪ **Pose features (defender's torso angle, both fighters' torso angles, hip-height gap):** the only idea aimed at
  the camera-angle question. No new pose run: the choke-light pose job (`save_crop_poses.py`, another session) saves
  skeletons at the neck-crop times. It had finished 1 clip when this ran. When it is done, a pose variant can reuse
  its output on the frozen attempts that have neck crops, with no model pass. Coverage is unknown until then.
- ⚪ **DINOv2 (ViT-S/14, weights already cached) and more frames per second:** both need the fighter crops recomputed
  from video (person detection, then features). Only about 42 of the 60 frozen fights still have video on disk, so the
  training set would shrink to about 88 attempts. Rough CPU estimate: about 2,500 frames, **15 to 30 min** on the
  shared CPU (estimate; a one-clip pilot would firm it up). It would also change the pipeline the new fights need.
  Given that none of the cheap tries moved the score, the expected gain is small (a guess). Waiting for the owner's go.

## Freeze (approved by the owner, 2026-12-08)

> **Opponent-flattened reader, frozen 2026-12-08:** the recipe of 2026-12-07, **unchanged**. CLIP ViT-B-32
> (`laion2b_s34b_b79k`) features of the detector's fighter crop and its mirror, 2 frames per second; logistic
> regression C = 0.1 with balanced classes; no training frames before the attempt start; attempt score = mean over
> seconds 1–4; cut-off 0.5; label = `opponent_flattened` at 2 s. Training fights: the 60 in
> `research/attempt_clf/flattened_frozen_fights.txt`, current labels. Cross-validated on them: ROC-AUC 0.73
> (0.60 to 0.85), κ 0.37 (the 0.34 of 2026-12-07 before one re-timing). Six cheap variants were tried and none
> passed the rule set beforehand (`reports/flattened_variants.md`).
> **New fights need:** `python -I research/attempt_clf/attempt_clf.py --crop` (fighter-crop features), then
> `python -I research/attempt_clf/clip_details_try.py --new`, **once**. Bar unchanged: κ ≥ 0.40 and a ROC-AUC range
> above 0.50.

The owner declined the pose and DINOv2 tries (2026-12-08), so this version is final for the clean test.

**Clean test = only the fights in `NEW_TEST_FIGHTS.md` (owner, 2026-12-08).** `oliveira_chandler2_ufc309.mp4` is
**not** a test fight: it was fetched to teach back attacks (about 10 minutes of back control), so it may join training
for other parts. As written, `clip_details_try.py --new` scores every labeled fight outside the frozen list, so before
it runs, it must be limited to the `NEW_TEST_FIGHTS.md` clips. Otherwise this fight would be scored too, and its
attacker's 10 frozen attempts dropped from training.
