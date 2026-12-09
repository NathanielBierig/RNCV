**Problem:** CLIP was given every labeled detail early on and read none of them, but the leg tests never had a fair chance.
Body triangle was tried three times: whole fighter crop 0.61 (κ 0.17, 52 attempts), then neck crops 0.46 and 0.43
(31 and 38 attempts) (`reports/factor_pilot.md`). The neck crop is cut around the heads, so the legs are mostly
outside it. The arm reader only worked once it had its own tight crop and about 84 attempts. Legs never got either.

Posted: https://github.com/NathanielBierig/RNCV/issues/17

**Speculative:** to discuss before any work. The idea is an on-screen indicator (like the back-attack detector's), for example "body triangle: likely", not a full detector that labels attempts on its own. If legs work, the same could be tried for other details.

**Scope:** one fair test of leg control (`control`: body triangle vs hooks or less) from video.
- New local crop around the fighters' hips and legs, made from `data/clips/` (kept locally since 2026-11-01). Check
  `tools/save_neck_crops.py` and reuse its approach; the pose model's hip and knee points may place the crop.
- Same recipe as the arm reader: CLIP ViT-B-32 features plus logistic regression, leave-one-fight-out, on all
  labeled attempts that have a `control` value.
- Write the success bar before running: ROC-AUC and κ, with κ ≥ 0.4 as the bar used elsewhere.
- Report honestly, including a null result. Crops and footage stay local; no Kaggle.
- No changes to models or scores.

**Why it matters (and why it may not):** a leg reader helps the main goal, the computer labeling an attempt on its
own. It does not help the science much: leg control showed no single-attempt effect in the finish model, only help on
later attempts.

**If it works:** try the same "own crop per detail" idea on the defender's hands (two-on-one), which was the only
hint above chance (DINOv2, 38 attempts).

**Done when:** one report gives the leg reader's ROC-AUC and κ on all labeled attempts, with its crop examples
checked by eye.
