**Problem:** the arm reader (CLIP ViT-B-32 + logistic regression on its own neck crop) is the only detail the computer
reads above chance (ROC-AUC 0.72, κ 0.37). Can the same recipe, unchanged, read three more labeled details, each from
its own crop? Extends issue 17 (legs) to opponent flattened and grip.

Posted: https://github.com/NathanielBierig/RNCV/issues/19

**Speculative:** one run, no tuning, not part of the pre-registered science.

**Scope:**
- Leg control (`control`: body triangle vs hooks or less): new hips-and-legs crop (`tools/save_leg_crops.py`), checked by eye.
- Opponent flattened (`opponent_flattened`): the detector's existing fighter crop.
- Grip (`rnc_style`: figure-four vs other grips): the existing neck crops.
- Bar written before running: ROC-AUC with a fight-bootstrap 95% range and κ, pass at κ ≥ 0.4; with three tries one may pass by luck.
- Footage and crops stay local. No changes to existing files, models or scores.

**Result (2026-12-07, `reports/clip_details_try.md`):**
- 🔴 Legs: 0.42 (0.29 to 0.57), κ −0.13, 88 attempts / 41 fights. Null, even with its own crop.
- 🟡 Opponent flattened: 0.73 (0.60 to 0.85), κ 0.34, 114 attempts / 60 fights. A signal, below the bar.
- 🔴 Grip: 0.44 (0.28 to 0.62), κ 0.02, 80 attempts / 38 fights. Null.

**Open:** moved to issue 21 (`learning/tickets/flattened-reader.md`): training fights frozen, camera-angle check done, clean new-fight score pending. Issue 17 (legs) closed as null.

**Done when:** done (2026-12-07); the follow-up lives in issue 21.
