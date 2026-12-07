Posted: https://github.com/NathanielBierig/RNCV/issues/21

**Problem:** the arm reader's recipe, unchanged, read "opponent flattened" from the detector's fighter crop: ROC-AUC
0.73 (95% 0.60 to 0.85), κ 0.34, on 114 attempts / 60 fights (issue 19, `reports/clip_details_try.md`). That's close to
the arm reader (0.72, κ 0.37) but below the 0.4 bar, and it was one of three tries, so it may be luck.

**Camera-angle check (done 2026-12-07):** on the same 88 attempts, the whole frame scores 0.78 (κ 0.48) against the
fighter crop's 0.81 (κ 0.50). So the reader may partly see the camera angle or scene, not only the posture. Not ruled
out, not proven. The subset was chosen after the first run, so its above-bar κ is not a pass.

**Plan:**
- No tuning on the current attempts (tuning on the same attempts inflates the score, the arm reader's caveat).
- Training fights frozen: `research/attempt_clf/flattened_frozen_fights.txt` (60 fights, 116 attempts).
- When new fights are labeled (`phase3_labels/NEW_TEST_FIGHTS.md`), before they join any training:
  1. `python -I research/attempt_clf/attempt_clf.py --crop` to compute their fighter-crop features.
  2. `python -I research/attempt_clf/clip_details_try.py --new`, **once** -> `reports/flattened_new_fights.md`.
- Bar, set now: κ ≥ 0.4 and a ROC-AUC range above 0.5 on the new fights. Few new attempts give a wide range (estimate:
  the four queued fights hold only a handful).

**Done when:** the clean new-fight score is in the report and the owner decides keep or park.
