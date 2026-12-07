# Decision log

Newest last. Owned by the secretary session.

## Made
| Date | Decision | Why |
|---|---|---|
| 2026-10-18 | Direction = science-based RNC study (which details predict a finish) + live finish-probability overlay as the showcase | Gives a credible result plus a demo; fits $0 budget and a laptop |
| 2026-10-18 | Footage: UFC only, no gym or other promotions ([FOOTAGE.md](../FOOTAGE.md)) | Elite defense isolates technique from skill gap. Label from legal streams; private local clips for pose, never uploaded |
| 2026-10-18 | Added RNC style tags (figure_four, palm_to_palm, gable, wrist_pull, short_choke, one_arm) and `back_context` | The BJJ-relevant question is which grip/style finishes, not just whether a choke happens |
| 2026-10-18 | Repo = RNCV (dedicated git repo) | Keeps history clean and shareable as a portfolio piece |
| 2026-10-18 | Phase 2 eval = time-block folds, not leave-one-sequence-out | Each VICOS sequence drills only 2–4 positions; per-video splits leak (synced cameras) |
| 2026-10-19 | User approved PREREG v0.2 (to be frozen as v1.0 by the main session). Atypical chokes (e.g. one-armed) are to be tagged and kept out of the main model; rule to be added before freeze | Fixes the exclusion before any outcome is seen |

## Pending
| Decision | Status | My recommendation |
|---|---|---|
| Freeze PREREG v1.0 (commit) | 🟡 approved by user 2026-10-19, waiting on main session | Commit with the atypical-choke rule |
| Phase 5/6 option choice | ⚪ memo coming at `docs/internal/DECISION_PHASE5_6.md` | Decide after reading the memo |
| Men's fights only? | 🟢 amendment A1 committed 62af7c8; needs a dated PREREG amendment before main labeling | Decide before the 150-attempt labeling; state it in the write-up |
| Mid-attempt change log (body lock, hooks, arm switch) in labeler + how to treat it statistically | 🟢 shipped by Main (af79470), press G | Log changes with timestamps as exploratory/time-varying only; keep primary model at the L=2 s landmark (avoids the 'longer attempts succeed more' bias) |
| PREREG amendment A2: new variable `upper_body` (body_lock / seatbelt / none), descriptive and secondary-hazard only | 🟢 approved by user 2026-10-21 (Main to record and commit) | Approve: it is added before any real labeling, and it is not a primary predictor |
| 2026-10-21 | Oliveira vs Holloway R1: the 4 labeled attempts are real RNC attempts, all failures: keep. Moreno vs Royval R1: mark unwatchable (poor video quality) | User checked the footage |
| 2026-11-22 | Label cleanup: apply the Du Plessis-Till tap fix (stats anchor) and drop the Poirier-Saint Denis duplicate; keep rows with clock errors and estimate their round times, tagged `clock_estimated` | User: round time is not important; the tag allows a sensitivity check without them |
| Idea (not now): fatigue / round-progress factor (none in round 1, more after round 2; direction unknown, could go both ways) | ⚪ park for the BJJ coach / expert | Ask the coach before adding anything; a new factor would need a dated PREREG amendment |
| 2026-11-22 | User finished all downloaded fights and refreshed the labeler. **HOLD until the user says go (2026-11-23)**: no label edits, queue moves, downloads or commits of label data. Then: apply clock fixes, fix Covington-Masvidal attacker (Covington attacked every time), Poirier-Saint Denis attacker = Saint Denis, mark Crute-Erslan unwatchable, Oleinik-Hunt labeled, move done fights out of todo, download more, snapshot | User's call; avoids overwriting the open labeler |
| 2026-12-03 | Owner keeps finish model v0.8 as current (v0.7c without "both hooks" and "chin tucked"). Approved today; it became the code default on 2026-10-28 with no approval recorded | The labels are too few to show an effect for either input (not evidence that they don't matter) |
| 2026-12-03 | Set before any rerun: v0.7c and v0.8 will be scored on all usable attempts and on those labeled after v0.8 was chosen. v0.7c replaces v0.8 only if it beats it on the newer attempts and the 95% range of the difference excludes zero | A tiny gap can flip by luck; fixing the rule first stops it being picked to suit the result |
| 2026-12-03 | Remove the replay's hand-set finish-chance rules (HP boost and never-drops), as a ticket | The screen should show the tested model |
| 2026-12-03 | Deep-lock rule: the two-on-one should keep 50% of its value (was 25%). Set before any rerun; the rerun reports 25%, 50% and 100%, and 50% stays unless another clearly wins on the newer attempts | Owner's judgment: the two-on-one still works sometimes. Not a measured value |
| 2026-12-03 | HP bar stops at 5 until a finish, in the replay, browser app and explorer alike (display only; not yet built). Unclear details keep counting as halfway | A defender shown at 0 HP who keeps fighting looks broken; HP is an estimate |
| 2026-12-07 | Detector's "last few seconds" step (the past ~2-4 s of picture fed in with each frame; `context()` in `research/attempt_clf/detector_v2.py`): keep it for now and explain it (issue #11). Set before the new-fight test: score the detector with and without it on the new fights; it stays only if it scores higher there and the 95% range of the gap is above zero, otherwise it is removed (the simpler version wins a tie) | It helped at 19 fights (0.70 vs 0.74) but is tied at 58 (0.79 vs 0.79, rerun 2026-12-07; PR-AUC 0.24 vs 0.26). The demo and the reported 0.79 already use it. Fixing the rule first stops it being kept or dropped to suit the result |
| 2026-12-07 | Names, set with the glossary (`CONTEXT.md`, issue #12): **Defender HP** ("HP" for short; not choke meter, air, consciousness or health bar; settles the open "keep choke meter?" item); **back-attack detector** ("detector" for short; not attempt detector); **false positive** (not false alarm); **arm position reader** (not arm reader). Old names are swapped out of current docs under issue #3; dated records keep theirs | One word per idea. The detector in practice finds back attacks broadly, not choke starts, so "attempt detector" overclaimed |
