Posted: https://github.com/NathanielBierig/RNCV/issues/22

**Priority: high (owner, 2026-12-08).**

**Problem:** two new vision parts sit just under the goal, and neither is in the pipeline yet:
- the opponent-flattened reader: ROC-AUC 0.73, κ 0.34 (issue 21);
- the "choke on" light: ROC-AUC 0.67 within an attempt (issue 18).

The arm reader (0.72, κ 0.37) is also under the κ 0.4 goal but already runs in the pipeline. Leaving out every part
under the goal would throw away parts that are nearly as good as the one we already use.

**Idea (owner's view):** a part that is close to the goal still deserves a place in the pipeline, *if* an analysis
shows it is reliably better than guessing and doesn't make the end result worse. **The goals stay as they are**
(κ ≥ 0.4, and each part's own pass bar). Nothing is lowered. Each part is shown with its progress toward its goal
(e.g. "flattened: likely · κ 0.34 of 0.40 goal"), hedged, never as fact. The owner may revisit how strict the κ goal
should be later; it is not changed here.

**Scope:**
1. **Analysis per candidate** (flattened reader, choke-on light; arm reader as the reference). Each is scored once on
   clean new fights against its existing goal, plus three checks:
   - its false alarms on ordinary footage;
   - the camera-angle check for flattened;
   - whether its calls hold up when the detector, not a person, gives the attempt start.
2. **Does it help the finish odds?** Feed the computer-read values into the current finish model (v0.8, `docs/MODEL_SPEC.md`)
   in place of the hand labels, on frozen fights. Compare the odds' accuracy with hand labels and with no detail at all.
   A part only joins the odds if it doesn't make them worse.
3. **Integrate** the parts that are better than guessing on new fights into the pipeline demo, as hedged indicators
   that show their score against the goal. Record the scores in `reports/CV_RESULTS.md`.

**Depends on:** issue 21 (flattened, clean test), issue 18 (choke-on light, Part 2), and the new-fight labels
(`phase3_labels/NEW_TEST_FIGHTS.md`).

**Not in scope:** lowering any goal; tuning a part on the attempts it is scored on; legs and grip (null, parked).

**Done when:** each candidate has a clean new-fight score shown against its goal, and the ones better than guessing
appear in the pipeline (and in the odds, if step 2 shows they help).
