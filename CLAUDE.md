# RNCV: instructions for Claude sessions

RNCV = RNC + CV. A UFC-only study of what makes rear-naked chokes finish (pre-registered science) and whether a computer can read it from video (main focus since 2026-11-01). The owner is an MMA fan, not an ML expert. Budget $0; laptop has no GPU; Kaggle for GPU (never with UFC footage).

## Start here (read these instead of asking for history)
1. `docs/internal/PROGRESS.md`: overall status (color-coded).
2. `docs/internal/BRIEF.md`: latest brief + pending decisions. `docs/internal/DECISIONS.md`: decisions made.
3. `docs/internal/HUMAN_TASKS.md`: the owner's to-do list, most urgent first.
4. Then only what the task needs: `docs/internal/PLAN.md` (phases), `research/rnc_science/PREREG.md` + `FACTORS.md` (science + code book), `phase3_labels/LABEL_SCHEMA.md`, `docs/FOOTAGE.md`.

## Rules
- **Git:** commit piece by piece with clear messages (`Phase N: ...`, `Docs: ...`, `Tools: ...`, `Research: ...`). **Ask the owner before committing**, except a really small change: a typo, link or formatting fix in a document, a few lines, no change to any number, claim or rule, and no code, labels or study files. **Always ask before pushing** to `origin main` (github.com/NathanielBierig/RNCV, **public**: the owner kept it public on 2026-11-01, so everything pushed is visible), listing what becomes public. Never push footage, secrets or personal paths. Ticket sessions may commit their own ticket's files under the rules above (ask first, then ask again before pushing). Other background helper sessions never commit; the main session does.
- **Issues:** ask before creating, commenting on or closing a GitHub issue; one approval may cover a batch the owner has seen.
- **To-dos vs tickets:** session tickets live in GitHub Issues. The owner's to-dos stay in `docs/internal/HUMAN_TASKS.md`, which may link to an issue but not copy it.
- **Current numbers live in one place:** vision scores in `reports/CV_RESULTS.md`; finish-model numbers in the top box of `docs/MODEL_SPEC.md`. The README may repeat headline figures. Other documents link to these instead of copying numbers. Refresh the README and linking documents when the owner publishes (a release, or showing the project). Dated records stay as written.
- **Footage:** UFC video never goes into git, Kaggle, cloud or social media. Only derived data (keypoints, timestamps, labels) is kept. Clips live in `data/clips/` (git-ignored) and are kept there after labeling (owner, 2026-11-01).
- **Science:** PREREG.md is frozen at v1.0 before pilot labeling; after that, only dated amendments. FACTORS.md is the single code book.
- **Python:** OpenCV/rtmlib need a short-path venv (`%USERPROFILE%\.venvs\ufc-cv`) because of a Windows long-path DLL issue.
- **Communication:** short, color-coded bullets (🟢 done, 🟡 in progress, 🔴 needs owner, ⚪ not started), terms defined on first use, estimates marked as estimates, honest about weak results. End with the owner's next action in bold. Batch the owner's to-dos into one notification. When the owner must judge several things (draft rules, decisions, findings), send them in medium batches, about 3 at a time with a before → after for each change: not one per message (too slow), not 7+ at once (too much to judge).
- **Venvs (short paths):** `%USERPROFILE%\.venvs\rncv` (pose, training), `ufc-cv` (OpenCV, pandas, Pillow, Kaggle CLI, QA, MVP demo), `clip` (open_clip image features).
- **Status:** four hypotheses tested, none confirmed. The detector finds choke moments partly, but has many false positives and can't find the choke start. The arm position reader (under chin vs over jaw) is weak; other details near chance. Odds and time from video: no gain. Scores: see "Current numbers" (don't copy them here). Overview: `docs/internal/PROGRESS.md`. Clean new-fight test: `phase3_labels/NEW_TEST_FIGHTS.md`. Pilot: `docs/paper/PILOT_REPORT.md`.
- **Background work:** for tickets and listed tasks, do only what the owner listed or agreed, then stop and report, so the owner stays in the loop. The owner may let long jobs run while away (e.g. rendering videos, number crunching) without stopping to report. Start sessions or scheduled tasks only when the owner asks. Commit, push and issue rules still apply. Don't burn tokens.
- **Cheap CPU jobs (owner, 2026-12-08):** the laptop's CPU is scarce. Always: use as few frames as the task needs (every 2nd–4th frame, or only the seconds being scored), run a small trial first and scale up only if it shows something, reuse saved poses and features instead of re-running models, and give a CPU-time estimate and wait for the owner's go before anything over about 30 minutes. **When other jobs are already using a lot of CPU** (about 80% or more, or another model pass running): start heavy jobs at BelowNormal priority, run one heavy job at a time, and queue new heavy jobs until the busy one finishes instead of running them side by side.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues (public repo). See `docs/agents/issue-tracker.md`. Ask the owner before creating, commenting on or closing an issue (see Rules). Label every issue with the triage labels below.

### Triage labels

The five default labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` + `docs/adr/` at the root. See `docs/agents/domain.md`.
