# Background work in progress (started 2026-12-06)

Owner is away and cannot review changes. **Rule for every session below: analysis only. Nothing official changes**
(no edits to `docs/MODEL_SPEC.md`, model code, PREREG.md, FACTORS.md; no commits). Results go to `reports/` as new files.
If a result is conclusive, the owner decides later whether to apply it, then reruns and checks it is worth it.

| # | Task | Status | Output (expected) | Needs owner? |
|---|------|--------|-------------------|--------------|
| 1 | Rerun finish model on the full attempt set (was 71 of 74 usable, 73 attempts / 43 fights fitted; about double the data now). Compare with v0.8: multipliers, labels-only view, Brier vs baseline | ⚪ pasted into a chat, not confirmed started | new file in `reports/` | no |
| 2 | Pipeline demo video (ticket: `tickets/pipeline-demo.md`, issue 14). Non-labeled fight (Pantoja or Oliveira), slow-mo clean choke. Footage stays local | ⚪ same | git-ignored local folder | maybe: if the clip is not in `data/clips/` |
| 3 | Finish % from 2 s: no attempt finishes at 2 s, so early values mislead. **Analysis only**: find the earliest real finish, show Brier by time into the attempt, test alternatives (start later, low-confidence flag) as side-by-side numbers. Also check the HP rule (floor 5%, jumps to 100 on finish; 8 of 40 finishes hit 0, 5 of 34 failures hit 0) | ⚪ same | new file in `reports/` | no |
| 4 | Fatigue (attacker, 0.6x) vs blood loss (defender HP) pull in opposite directions. Data check only | 🔴 held until owner is back | note in `reports/` | no |
| 5 | 🔴 **OWNER REMINDER: check how the first video came out, then make the SECOND video: the failed process** (skeletons mixing joints, 4 of 48 frames; the things that did not work) | ⚪ not started | git-ignored local folder | yes: check video 1 first |
| 6 | Arm reader on the ~30 attempts not in the original 84 (settings frozen, no retuning) | ⚪ prompt A (2026-12-07) | `reports/arm_reader_holdout.md` | no |
| 7 | CLIP for choke start on crops already on disk, within-attempt test, success bar written first | ⚪ prompt B | `reports/clip_choke_start.md` | no |
| 8 | PREREG dated amendment 150 -> 120, written blind to results; confirmatory test held | ⚪ prompt C, owner reviews diff, main session commits | PREREG.md, PILOT_REPORT.md | yes: review diff |

## Prompt for task 3 (analysis only version)
Read CLAUDE.md and docs/MODEL_SPEC.md. The finish % is shown from 2 seconds into an attempt, but no attempt actually
finishes at 2 seconds. Do analysis only: do NOT change the model, the display rule or any existing file. Confirm the
earliest real finish time from the data. Report Brier scores by time into the attempt, and compute (without applying)
what the scores would be under alternatives such as starting the display later or marking early values low-confidence.
Also check the HP rule (floor 5%, jumps to 100 on finish) against the data. Save everything to a new file in reports/.
Don't commit. End with a short color-coded summary and one bold next action.

## When the owner is back
1. Read the new files in `reports/`; check each session's chat for anything it flagged.
2. For anything conclusive, apply the change in the main session, rerun, and compare before committing.
3. Update this table (🟢 done / 🟡 partial / 🔴 stuck).
