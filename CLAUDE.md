# RNCV: instructions for Claude sessions

RNCV = RNC + CV. A UFC-only study of what makes rear-naked chokes finish (pre-registered science) and whether a computer can read it from video (main focus since 2026-11-01). The owner is an MMA fan, not an ML expert. Budget $0; laptop has no GPU; Kaggle for GPU (never with UFC footage).

## Start here (read these instead of asking for history)
1. `docs/internal/PROGRESS.md`: overall status (color-coded).
2. `docs/internal/BRIEF.md`: latest brief + pending decisions. `docs/internal/DECISIONS.md`: decisions made.
3. `docs/internal/HUMAN_TASKS.md`: the owner's to-do list, most urgent first.
4. Then only what the task needs: `docs/internal/PLAN.md` (phases), `research/rnc_science/PREREG.md` + `FACTORS.md` (science + code book), `phase3_labels/LABEL_SCHEMA.md`, `docs/FOOTAGE.md`.

## Rules
- **Git:** commit piece by piece with clear messages (`Phase N: ...`, `Docs: ...`, `Tools: ...`, `Research: ...`), then push to `origin main` (github.com/NathanielBierig/RNCV, **public**: the owner kept it public on 2026-11-01, so everything pushed is visible; never push footage, secrets or personal paths). Background helper sessions never commit; the main session does.
- **Footage:** UFC video never goes into git, Kaggle, cloud or social media. Only derived data (keypoints, timestamps, labels) is kept. Clips live in `data/clips/` (git-ignored) and are kept there after labeling (owner, 2026-11-01).
- **Science:** PREREG.md is frozen at v1.0 before pilot labeling; after that, only dated amendments. FACTORS.md is the single code book.
- **Python:** OpenCV/rtmlib need a short-path venv (`%USERPROFILE%\.venvs\ufc-cv`) because of a Windows long-path DLL issue.
- **Communication:** short, color-coded bullets (🟢 done, 🟡 in progress, 🔴 needs owner, ⚪ not started), terms defined on first use, estimates marked as estimates, honest about weak results. End with the owner's next action in bold. Batch the owner's to-dos into one notification.
- **Venvs (short paths):** `%USERPROFILE%\.venvs\rncv` (pose, training), `ufc-cv` (OpenCV, pandas, Pillow, Kaggle CLI, QA, MVP demo), `clip` (open_clip image features).
- **Status (2026-12-02):** 119 labeled rows; four hypotheses, none confirmed. Detector frame ROC-AUC 0.79 (58 fights) but many false alarms and no choke start. Arm reader (under chin vs over jaw) ROC-AUC 0.72, κ 0.37 (below the 0.4 bar), weak from the detector's start; other details near chance. By stage: `reports/CV_RESULTS.md`. Clean new-fight test pending (`phase3_labels/NEW_TEST_FIGHTS.md`). Odds/time from video: no gain. Model v0.8 (`docs/MODEL_SPEC.md`); `docs/paper/PILOT_REPORT.md` covers the 75-attempt pilot.
- **Background work:** start sessions or scheduled tasks only when the owner asks (they often do: "make an agent", "keep running"). Within a granted window, move on to the next issue instead of stopping to report. Don't burn tokens.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues (public repo). See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` + `docs/adr/` at the root. See `docs/agents/domain.md`.
