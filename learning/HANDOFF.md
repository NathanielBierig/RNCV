# Handoff: teaching sessions (updated 2026-12-05)

Start a new session in this repo folder (not a separate worktree: learning/ is uncommitted) and paste:

> /mattpocock-skills:teach Continue my RNCV lessons. Read learning/HANDOFF.md and the files it lists first.

## The request
Understand the project well enough to explain it in an interview, including how the current results were reached.
Reads Python well, new to computer vision and statistics, project mostly AI-built.

## Rules
- Only write inside learning/. Don't change other files or commit without asking. Repo is public.
- Plain English, short chunks, point to files and lines, say "inferred" when a reason isn't written, never invent numbers.
- One lesson per question. Learner explains it back, gets corrected, then move on.
- At the end: a short spoken pitch and likely interview questions.

## Questions, in teaching order
1. ROC-AUC; what 0.79 and 0.72 mean and don't
2. How CLIP works; logistic regression on top
3. Is 0.79 just detecting fighters; what it measures
4. Pose model vs CLIP; what the fine-tuning changed
5. Finish model: labels only? expert estimates, HP
6. Why results improved, what failed, was it more labels

## Where we are
- Written: lessons/0000-before-roc.html, lessons/0001-roc-auc.html, reference/code-names.html.
- Lessons 1 to 3 done (see learning-records/0005). Curriculum: reference/curriculum.html. Lesson 4 done (learning-records/0006). Lesson 5 written (lessons/0005-finish-model.html); quiz and explain-back pending. Lessons 6 and 7 written ahead at the learner's request (2026-12-05); not yet taken.
- Tickets posted, not part of the lessons: issues 13 (readable code), 14 (pipeline demo), 15 (CLIP crop), 16 (arm position over time). Copies in tickets/.
- Background analysis sessions started 2026-12-06 while the learner is away: see BACKGROUND_STATUS.md (analysis only, nothing official changed).
- Nothing is committed, on purpose: the repo is public and a later push would publish these notes.

## How to make lessons from now on
Shorter pages; plain English first, only a few lines of code; more diagrams; more practice questions; define every
new word before using it; translate code names (see reference/code-names.html).

## Read
MISSION.md, NOTES.md (preferences, corrections to the old map, things to check), learning-records/, GLOSSARY.md,
RESOURCES.md. Lesson parts: assets/ and scripts/build_code.py.
