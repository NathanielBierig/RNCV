# Proposal: follow the arm position through the whole attempt (issue #16)

2026-12-08. Design only. Approved by the owner on 2026-12-08 ("ok, do exactly what you said").

## Problem
The arm reader (`research/attempt_clf/arm_reader.py`, frozen 2026-12-02) gives each attempt one answer: it averages
its per-moment scores over seconds 1 to 4 and compares that with the label at second 2. A later change of the arm
(over the jaw → under the chin, or back) is never counted.

## What we found (read-only check)
- **The finish model is not affected.** It already follows the arm through the whole attempt from the labels: the
  2-s value plus every change logged with the G key (`state_changes`), see `docs/MODEL_SPEC.md`.
- **This matters only for reading the arm from video automatically**, and that reader is still weak and not yet
  checked on new fights (#22).
- **Changes are uncommon:** 11 of 119 attempts (4 over → under, 7 under → over; count of 2026-12-04).
- **The cheap fix is almost free:** the reader already scores every moment; it just averages them away.

## Recommendation
1. **Park until the new-fight test (#22) has run.** If the reader fails there, this work is moot.
2. **If it passes:** a new dated reader version keeps the per-moment scores over the whole attempt (no 1–4 s
   average), with light smoothing over time so single frames don't flip the reading. Check it against the 11
   attempts that change. Never touch the frozen version or the #22 test fights.
3. **No sequence model for now** (a model that reads many frames at once): too few changing attempts to train or
   test it.

## Labeling needed
None. The G-key changes already logged are the check set.
