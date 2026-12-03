# Spec: make RNCV's docs, rules and on-screen numbers match what was tested (draft 2, 2026-12-03)

## Problem Statement

I need to understand RNCV well enough to explain it. Some rules slipped in that I never agreed to, current numbers are copied into many documents and have drifted apart, one published uncertainty range has no script behind it, and the replay video shows a finish chance that differs from the model I tested.

## Solution

Rules say what I actually want. Current numbers live in one place. Every published number can be traced and rerun. Every screen shows the tested model, plus only the display rules I chose and disclosed. Others can later try the detector, if that can legally be shared.

## User Stories

1. As the owner, I want sessions to ask before committing unless the change is really small, so that I understand what changes.
2. As the owner, I want sessions to always ask before pushing, so that nothing becomes public by surprise.
3. As the owner, I want sessions to ask before creating or commenting on an issue, so that public text is mine to approve.
4. As the owner, I want sessions to do only listed tasks, so that work does not pile up faster than I can follow.
5. As the owner, I want to explicitly allow long unattended runs, so that slow computer-vision work continues while I am away.
6. As the owner, I want session tickets in GitHub Issues and my to-dos in my to-do list, so that nothing is duplicated.
7. As a reader, I want current numbers in one place that other documents link to, so that they cannot disagree.
8. As the owner, I want other documents refreshed when I publish, so that what I show is current.
9. As a reader, I want dated records left as written, so that history stays honest.
10. As a reader, I want to see how many attempts the finish model was scored on, so that I do not assume it uses every label.
11. As the owner, I want a script that recomputes the detector's uncertainty range, so that I can defend it.
12. As the owner, I want v0.7c and v0.8 rerun on the newer labels, so that the effort spent labeling is used.
13. As the owner, I want the switching rule fixed before the rerun, so that nobody can say I chose it to suit the result.
14. As the owner, I want a two-on-one in a deep lock to keep half its value, so that the model matches my view that it still works sometimes.
15. As a viewer, I want the replay to show the tested model's finish chance, so that the number means what the README says.
16. As the owner, I want affected public media re-made, so that old boosted numbers are not shown as model output.
17. As a viewer, I want the HP bar never to read zero while a fighter is still defending, so that the display does not look broken.
18. As a reader, I want the HP floor disclosed, so that I know HP can be wrong.
19. As a reader, I want unclear details to count as halfway and to know how often that happens, so that I can judge the data.
20. As the owner, I want a list of unused code with reasons, so that I approve what is archived.
21. As a visitor, I want to know the detector app only runs on the owner's setup today, so that I am not misled.
22. As a visitor, I want to try the detector on my own clip one day, so that I can judge it myself.

## Implementation Decisions and Done-When Checks

### A. Rules (do first)
- **Git:** ask before committing, except a really small change: a typo, link or formatting fix in a document, a few lines, no change to any number, claim or rule, and no code, labels or study files. Always ask before pushing and list what becomes public.
- **Background work:** only listed tasks or agreed tickets, then stop and report, unless I explicitly say otherwise. Commit and push rules still apply.
- **Issues:** ask before posting or commenting; one approval may cover a batch.
- **Tracker split:** session tickets in GitHub Issues; my to-dos stay in my to-do list, which may link but not copy.
- **Current numbers:** the computer-vision results report holds vision scores; the model spec's top box holds the finish model. The README may repeat headline figures. Other documents link. They are refreshed when I publish (release or show the project).
- *Done when:* the project instructions state all of these, and no older rule contradicts them (including the automatic commit-and-push rule and the copied status scores).

### B. Honest text now (documents only)
- Beside the finish model's score in the README: "scored on 73 attempts".
- In the README: the detector app currently needs files that exist only on my laptop.
- In the README, until media are re-made: the replay's finish chance is boosted by a hand-set rule.
- Code tour: its finish-model link points at the older base version; point to how the current model is built.
- Stale items: progress notes, roadmap, app notes, model spec top box and its HP-floor wording; the pre-registration freeze still listed as pending (frozen 2026-10-19, before the first label commit); the HP-name and tap-result choices still listed as open (first confirm on screen that they are settled).
- *Done when:* no document presented as current disagrees with the two sources in A, and dated records are untouched.

### C. Replay display
- Remove both the HP boost and the never-drops rule on the finish chance.
- Re-make any public media that used them (first list which did).
- Whether a long squeeze raises the chance may be tested later inside the model.
- *Done when:* for the same position, replay, browser app and explorer show the Python model's finish chance, and every public image or video is either re-made or confirmed unaffected.

### D. HP floor
- HP stops at 5 until a finish, in the replay, browser app and explorer. Display only: finish chance and published scores do not change. At a finish it may go to 0; after an escape it recovers as before.
- Docs say HP is an estimate that can run out before a fighter does.
- *Done when:* no screen reads below 5 before a finish, and the disclosure is written.

### E. Detector uncertainty range
- Resample whole fights; save the script, its seed and its output.
- If the result differs from 0.75 to 0.83, publish the new one.
- *Done when:* one command reproduces the published range.

### F. Model rerun
- v0.8 stays current meanwhile.
- Before running: confirm the rerun does not touch anything the pre-registered study holds back for testing, and count the usable attempts.
- Score v0.7c and v0.8 on all usable attempts and on those labeled after v0.8 was chosen.
- v0.7c replaces v0.8 only if it wins on the newer ones and the 95% range of the difference excludes zero.
- Deep-lock rule: report the two-on-one keeping 25%, 50% and 100% of its value. 50% is the new value and stays unless another clearly wins on the newer attempts. It is my judgment, not a measurement.
- Report how often each detail was unclear.
- *Done when:* one saved report has all of the above, and published numbers and the app's model match the chosen version. Report either way.

### G. Unused code
- Audit; each file gets a reason. I approve the list before anything moves to the archive. Keep the pre-publish safety check unless the audit shows it is replaced. Fix inefficiency only where something is actually slow or confusing.
- *Done when:* the approved files are archived and the documented commands still run.

### H. Sharing the detector (later)
- Check licenses and what footage-derived data may be shared, before packaging.
- *Done when:* either a fresh copy of the repository runs the app on a user's own clip, or a written reason says why not. State that it is untested on non-broadcast footage.

## Testing Decisions

- A good test checks what a user sees, not how the code is arranged.
- **Main check:** for a set of positions, the finish chance and HP shown by the replay, browser app and explorer equal the Python model's output after the HP floor. Include a deep lock with a two-on-one, an unclear detail, and a long squeeze that reaches the floor. Prior art: the existing check of the browser model against Python.
- The range script and the rerun are checked by rerunning them from the repository and matching the saved report.
- Document edits need no tests.

## Open Items (not decided)

- The detector's "last few seconds" step no longer improves its score (0.79 with and without). Keep it, remove it, or just explain it?
- A plain-English glossary of the project's terms has not been written.

## Out of Scope

- Any change to the pre-registered study; that needs a dated amendment.
- **Not reviewed, and possibly important (for another time):** the plan, footage and labeling documents, and any other design rules not named above. This review was partial.
- New model features, new labels, detector improvements.

## Further Notes

- The repo is public: no footage, secrets or personal paths in issues.
- No code changes without my OK.
