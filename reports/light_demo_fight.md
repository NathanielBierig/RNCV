# Choke-on light on the demo fight (Oliveira vs Gamrot), and a plan for the pipeline demo (#22 step 3 prep, #14)

2026-12-08, overnight. Nothing committed. `tools/mvp/blind_demo.py` was not edited.

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

**Terms.**
- **Choke-on light:** the vision part that says "a choke is on now" from the neck crop, once a second.
- **In-sample:** the model was trained on this same fight, so its output here is not evidence of how well it works.
- **Leave-out version:** the same recipe retrained without this fight and without any other fight where the same attacker attacks. It's what a demo should show, the same rule `blind_demo.py` already uses for the arm reader.

## Bottom line

- 🟢 **Frozen light, as asked** (`choke_light_freeze.py apply`): 63 s clip, 46 neck crops, 10 filled seconds (no crop yet in the first 10 s), **one lit run from 21 s to 61 s (41 s)**.
  - Saved next to the test timelines: `data/attempt_clf/choke_light/frozen/oliveira_gamrot.mp4.webm.npz` (local, git-ignored).
  - ⚠️ **This is in-sample.** Fight `79865287be90e4be` is one of the light's 41 training fights: it trained on 86 neck crops from the attempt (and the 2 s before it) and 21 no-choke crops from this clip. So this timeline shows nothing about accuracy.
  - The hand label puts the choke at **34.7–58.8 s**. Even in-sample, the light came on **about 14 s early** (21 s). It may have been reading the back control before the choke, not the choke itself.
- 🟢 **Leave-out version** (new script `research/attempt_clf/light_demo_fight.py`): trained on 36 of the 41 frozen fights, after dropping this fight and Oliveira's 4 other attacking fights (11,617 crops). Frozen cutoffs, unchanged.
  - **Lit 38–40 s and 50–60 s** (14 lit seconds). Both runs sit inside the hand-labeled choke (34.7–58.8 s), turning on about 3 s after the hand start and staying on about 1 s past the tap. Nothing is lit before the choke.
  - It agrees with the in-sample version on the score's shape (correlation 0.85), but it's much less sure, which is what training on the fight does (the in-sample run is overconfident).
  - Saved as `data/attempt_clf/choke_light/demo/oliveira_gamrot.mp4.webm_leaveout.npz` (same arrays as `frozen/`: t, score, lit, filled), plus the clip's CLIP features (`..._b16.npz`), so the demo needs no new model pass.
  - Check: re-scoring the saved features with the frozen model gives exactly the `frozen/` file (max difference 0.0000).
  - One fight, one attempt: this is an illustration, not a score.

## Plan: the light in the pipeline demo (plan only, not built)

`blind_demo.py` has uncommitted changes from another session, so none of this is applied. The steps for whoever builds it:

1. **Use the leave-out timeline, not the frozen one.** The demo's own docstring promises "trained without this fight". For a new demo fight, run `light_demo_fight.py <clip>` once (a few minutes on CPU, estimate). It writes `demo/<clip>_leaveout.npz`.
   - Exception: a fight the frozen light never trained on (the five new test fights) can use `frozen/<clip>.npz` as it is. This holds only for the frozen version: the dated 2026-12-09 light trained on three of those fights.
2. **Read it, don't recompute it.** In `analyse()`, load the `.npz` into the cache (`res["light"] = (t, score, lit)`). That's 1 value a second, so no CLIP B-16 model is needed during rendering.
3. **Add a `"light"` layer** next to `"det"` in `layered()`. Suggested panel, in the existing dark rounded box:
   - small caps title **CHOKE ON?**
   - big word **LIKELY** when `lit`, **NO** when not, **NO VIEW** when `filled` (no neck crop);
   - a thin score line over time with the on and off cutoffs (like the detector strip);
   - a footer with the hedge and its score against the goal, from the clean new-fight test (`reports/newfight_test.md`), never the training numbers: *"passed its new-fight test: 6 of 6 caught (goal 50%), 0.73 false alarms/min (goal ≤ 1.0), 6 attempts, few"*.
   - The footer must say which model the score belongs to. The test score is the **frozen** light's; the panel runs the leave-out model (same recipe, 36 fights), which never had a clean test of its own. E.g. *"the frozen light passed its new-fight test (…); this demo uses the same recipe retrained without this fight"*.
   - Wording stays hedged ("likely", "a computer's guess"), never "choke!". Colour: grey when off, a soft green when on, not red.
4. **Where in the video:** one new step card after "Spot the back attack", e.g. *"Is a choke on? A third model reads the neck crop once a second."* Then show the light in the final full play, with the detector and arm reader panels. The panel needs a free spot; the bottom-left is taken by the detector, so stack it above it or swap the detector to a smaller strip (the builder's call).
5. **Last card (labels revealed):** add one line: *"Choke light: on 38–40 s and 50–60 s; the hand-labeled choke was 34.7–58.8 s."* Compute it from the timeline and `labels.csv` the same way `reveal_facts()` does for the detector.
6. **Check before showing:** the panel must read the leave-out file. Add an assert that the clip's fight is not in that model's training list, the way `newfight_test.py` refuses a light trained on a test fight.
7. **Record:** when step 3 of #22 is built, the light's new-fight score goes into `reports/CV_RESULTS.md` (the owner's call, not done here).

**Open for the owner (🔴, not urgent):**
- Is the hedge wording above OK ("LIKELY / NO / NO VIEW" plus the test score)?
- Show only the leave-out light in the demo? (Recommended, to keep the "never saw this fight" promise.)
