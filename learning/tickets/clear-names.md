# Posted 2026-12-04: https://github.com/NathanielBierig/RNCV/issues/13

**Title:** Make the computer-vision scripts readable: clearer names and one-line docstrings

**Problem:** Names such as `oof`, `X`, `y`, `p`, `te`, `el` and `grp` make the scripts hard to follow.

**Scope:** `research/attempt_clf/attempt_clf.py`, `detector_v2.py`, `arm_reader.py`, `research/model/state_model.py`.
- A plain-English docstring on every function.
- Descriptive names for unclear functions and variables; update every file that imports them.
- No behaviour change.

**Done when:** the detector and arm-reader scores and the finish-model output are the same before and after.

**Note:** `arm_reader.py` is frozen as of 2026-12-02 for the new-fight test. Rename it after that test, or confirm
that a names-only change is allowed.
