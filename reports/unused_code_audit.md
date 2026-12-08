# Unused code audit (issue #9, audit part only)

2026-12-08. Read-only: nothing was moved, deleted or edited. Archiving happens only after the owner approves this list (parent spec #1, section G).

## Summary

Scope: every file in `src/`, `tools/`, `research/` and `notebooks/` (153 tracked files plus 5 untracked ones), skipping `archive/`.

| Group | Files | Meaning |
|---|---|---|
| 🟢 Safe to archive | **10** | Nothing calls them, no document links them, and something else has replaced them |
| 🔴 Owner should confirm | **21** | Probably unused, but archiving them has a cost (a broken link in a dated report or lesson, data history, or a tool you may want again). The suggestion is to archive 15 of them and keep 6 for now (`angles.py` + output, `kaggle_yolo_pose_vicos.ipynb`, the duplicate pose wrapper, `release_check.py`, `title_preview.py`) |
| ⚪ Keep | **61** | Used by other code, run by a documented command, or the source of a result the public documents cite |
| 🟡 In use by an open ticket | **66** | Off limits for this audit. Re-audit them after #4, #5, #6 and #15 close |

**Documented commands:** all the commands and links in `README.md`, `docs/OPERATIONS.md`, `docs/CODE_TOUR.md` and `tools/app/README.md` point to files that exist, and every `--flag` they use is defined in its script. One oddity, now fixed: a how-to ran a script from `archive/` (see "Documented commands" below).

**Archiving is not deleting.** An archived file stays in the repository under `archive/`, so any result can still be rebuilt. Each script moves together with its saved output (`_output.txt` or `.log`). If a file that a lesson quotes ever moves, rerun `learning/scripts/build_code.py` so `learning/assets/code-data.js` matches.

## Owner decisions (2026-12-08)

- 🟢 The 10 "safe to archive" files: **approved and moved** to `archive/` (same sub-folders: `archive/notebooks/kaggle_finetune_pose/`, `archive/tools/mvp/`, `archive/tools/mvp/assets/`).
- 🟢 The 4 one-off detector tests: **approved and moved** with their outputs (6 files) to `archive/research/attempt_clf/` and `archive/research/critique/`. `reports/attempt_detector_v2.md`, `reports/mirror_try.md` and `research/critique/CRITIQUE.md` each got a dated note saying where the files went.
- 🟢 Batch 2: **approved and moved** (9 files): the old logo (`make_logo.py`, `rncv_logo.svg`, `rncv_logo_clear.png`, `rncv_logo_white.png`) to `archive/tools/mvp/assets/`; `restore_clips.py`, `restore_search.py`, `restore_shift.py` and `cleanup_clips.py` to `archive/tools/`; `kaggle_rtmo_vicos.ipynb` to `archive/notebooks/`. No links broke. `docs/ROADMAP.md` still names `cleanup_clips.py` in a dated item, which stays as written.
- ⚪ `tools/release_check.py`: **keep**.
- ⚪ Kept for now: `angles.py` + output (a lesson quotes it), `kaggle_yolo_pose_vicos.ipynb` (the how-to guide uses its output), `title_preview.py` (demo video in progress). The duplicate `notebooks/kaggle_finetune_pose/yolo_pose_onnx.py` needs a small code change before it can go.
- 🟢 `docs/OPERATIONS.md` line 48 **dropped**. The script was archived on purpose on 2026-12-02, and from `archive/` it would not have run anyway: its paths assume the original folder.
- Note: archived scripts keep their old relative paths, so to rerun one, move it back to its original folder first.

## How each file was checked

For every file, the audit searched the whole repository (code, documents, the learning pages, `phase3_labels/` scripts and `archive/`) for:
- an `import` of it, or a call that runs it;
- its file name in any document or README command;
- whether a newer file replaced it;
- whether its result is already written up in `reports/`, and whether a public document (README, roadmap, pilot report, `reports/CV_RESULTS.md`) cites that result.

Rule used: a script whose result a public document cites stays (⚪), so the number can be reproduced. A one-off whose result sits only in a dated report goes to 🔴, because moving it breaks that report's link, and dated records stay as written.

## 🟢 Safe to archive (10)

| File | Evidence |
|---|---|
| `notebooks/kaggle_finetune_pose/finetune_v2.ipynb` | Nothing refers to it (outside `archive/`). It trained pose model v2, but every script loads `models/rncv_pose_v1.onnx`. The v2 result is already in `reports/finetune_rncv_pose_v2_results.md` |
| `tools/mvp/learning_demo.py` | Second demo video. `docs/internal/PROGRESS.md` says it was dropped as too fast. The learning-process deck (`tools/mvp/learning_deck/`) replaced it. Nothing imports it |
| `tools/mvp/assets/make_badge.py` | Octagon badge prototype. The final logo is the wordmark (`make_wordmark.py`). Nothing calls it or uses its images |
| `tools/mvp/assets/make_variants.py` | Logo variants made for one review. Nothing calls it or uses its images |
| `tools/mvp/assets/rncv_badge_clear.png` | Written only by `make_badge.py`. No other file uses it |
| `tools/mvp/assets/rncv_badge_white.png` | Same as above |
| `tools/mvp/assets/variant_A_all_red.png` | Written only by `make_variants.py`. No other file uses it |
| `tools/mvp/assets/variant_B_red_V.png` | Same as above |
| `tools/mvp/assets/variant_C_wide_black_bar.png` | Same as above |
| `tools/mvp/assets/variants_sheet.png` | Same as above |

None of the 10 has a link that would break.

## 🔴 Owner should confirm (21)

| File(s) | Why it looks unused | Cost of archiving | Suggestion |
|---|---|---|---|
| `research/attempt_clf/onset_try.py` + `onset_try_output.txt` | One-off test of a separate "choke is starting" model. Its result is in `reports/attempt_detector_v2.md`. Nothing imports it | That report links both files; `reports/clip_choke_start.md` links the script | Archive, then add one dated note to the report saying the files moved |
| `research/attempt_clf/angles.py` + `angles_output.txt` | One-off test of camera cuts and shot types. Its result is in `reports/attempt_detector_v2.md`. Nothing imports it | That report links both files. Lesson `learning/lessons/0003-what-079-measures.html` quotes its lines 27–35 (copied into `learning/assets/code-data.js`), and `learning/NOTES.md` names it | **Keep for now:** a lesson teaches from it |
| `research/attempt_clf/extract_neck.py` | Head/neck crop features for the detector. Nothing reads its output (`feats_neck.npz`). `tools/save_neck_crops.py` only mentions it in a comment. The neck crops in use come from `save_neck_crops.py` | `reports/attempt_detector_v2.md` links it | Same as above |
| `research/attempt_clf/mirror_try.py` | One-off test of training on mirrored frames. Its result is in `reports/mirror_try.md`. Nothing imports it | That report links it (lesson `0006-history.html` links only the report, so it stays fine) | Same as above |
| `research/critique/shortcut_check.py` + `shortcut_check.log` | The critic's check on the old VICOS position classifier (VICOS is a public grappling dataset; this was a side experiment). Its result is in `research/critique/CRITIQUE.md` | `CRITIQUE.md` links both files | Archive both together, or leave them with the critique |
| `notebooks/kaggle_rtmo_vicos.ipynb` | Kaggle notebook that re-extracted VICOS body points with RTMO. Nothing refers to it | It is the only record of how the RTMO points behind `reports/vicos_baseline/metrics_gbm_swapaug_rtmo.json` were made | Archive. The side experiment is finished, but keep the notebook for provenance |
| `notebooks/kaggle_yolo_pose_vicos.ipynb` | Same idea with YOLO11m. Nothing refers to it by name | `docs/OPERATIONS.md` line 40 tells you to pass its output (`annotations_yolo11m-pose_stride1.json`) to `train_baseline.py` | Keep while that how-to line stays, or archive both together |
| `notebooks/kaggle_finetune_pose/yolo_pose_onnx.py` | Byte-for-byte copy of `src/yolo_pose_onnx.py` | `build_notebook.py` puts this copy into the notebook, so it can't move without a small code change | Not an archive move: let `build_notebook.py` read `src/yolo_pose_onnx.py`, then remove the copy (needs your OK, as a code change) |
| `tools/restore_clips.py`, `tools/restore_search.py`, `tools/restore_shift.py` | One-time recovery of labeled clips whose video was lost (Nov 1 to 7). No document or command refers to them | You'd need them again only if clips are lost again (clips are now kept after labeling) | Archive all three together (they import each other) |
| `tools/cleanup_clips.py` | Lists or deletes labeled videos that are already processed. The rule since 2026-11-01 is to keep clips, so `--delete` is off by default | `docs/ROADMAP.md` mentions it | Archive, since keeping clips is the rule, or keep it as a list-only check |
| `tools/release_check.py` | Older safety scan before going public. No current document refers to it | Not replaced by `make_public.py`: `release_check.py` scans the **git history** too, while `make_public.py` scans an exported copy that starts with fresh history. The repo is already public with its full history, so the history scan is still the more relevant check | **Keep** (recommended), and mention it in `docs/OPERATIONS.md` |
| `tools/mvp/title_preview.py` | Preview of the white title cards; its output goes to git-ignored `data/`. Nothing refers to it | Made 2026-12-07 for the current demo-video style, so it may still be in use | Keep until the demo video is final, then archive |
| `tools/mvp/assets/make_logo.py`, `rncv_logo.svg`, `rncv_logo_clear.png`, `rncv_logo_white.png` | Earlier logo. The final wordmark (`make_wordmark.py`, `rncv_wordmark.*`, `rncv_lockup.*`) replaced it. Only the two prototype scripts above use `make_logo.py` | None, once the two prototype scripts are archived | Archive together with the 🟢 logo prototypes |

## ⚪ Keep (61)

| Folder | Files | Why |
|---|---|---|
| `src/` (9) | `yolo_pose_onnx.py`, `referee.py`, `two_fighters.py`, `vicos_data.py`, `features.py` | Imported by other code (pose model wrapper, referee filter, two-fighter tracking, VICOS loaders) |
| | `pose_attempts.py`, `pose_smoke.py`, `train_baseline.py` | Run by commands in `docs/OPERATIONS.md` |
| | `back_rule.py` | Imported by two in-flight scripts (`flag_back_attempts.py`, `save_nochoke_crops.py`); result in `reports/back_rule.md` |
| `notebooks/` (3) | `kaggle_finetune_pose/finetune.ipynb`, `build_notebook.py`, `smoke_test.py` | The pose fine-tune behind `rncv_pose_v1`, linked from `docs/OPERATIONS.md` and `docs/KAGGLE_FINETUNE.md`; the generator and its local check |
| `research/attempt_clf/` (11) | `detector_v2.py`, `arm_reader.py`, `factor_neck.py` (+ output), `factor_pilot.py` (+ output), `learning_curve.py` | Code tour stops; imported by others; results cited in README, pilot report or `reports/CV_RESULTS.md` |
| | `detector_range.py` | The detector's 95% range (issue #8) |
| | `auto_odds.py` | "Odds from pixels alone" result cited in `docs/ROADMAP.md` and the pilot report |
| | `arm_frozen_fights.txt`, `flattened_frozen_fights.txt` | Frozen test sets; must never change |
| `research/` other (12) | `rnc_science/` (PREREG, FACTORS, POWER_NOTE, `prereg_analysis.py` + self-test, `power_recompute.py` + output), `coach_review/COACH_REVIEW.md`, `priors_evidence/` (3), `critique/CRITIQUE.md` | The study's frozen plan, code book and evidence; not code to archive |
| `tools/` (26) | `make_public.py` | **Pre-publish safety check: keep.** Nothing has replaced it (see `release_check.py` above for how the two differ) |
| | `labeler/` (2), `fetch_clips.py`, `save_neck_crops.py` | The labeling workflow; documented in `docs/OPERATIONS.md` |
| | `eval_harness/` (5, incl. `test_harness.py`) | The evaluation rules as code; the tests run with pytest, as `tools/eval_harness/README.md` says |
| | `build_report.py` | Rebuilds the pilot report PDF. Not in any how-to yet (see notes) |
| | `mvp/detector_live.py`, `hud.py`, `tracking.py`, `auto_demo.py` | Imported by the demos (`auto_demo.py` gives `arm_demo.py` its event step) |
| | `mvp/arm_demo.py`, `score_demo.py` | Code tour stop 8; `reports/arm_pipeline.md` |
| | `mvp/reel.py` | Makes the public `docs/media/rncv_reel.mp4` |
| | `mvp/learning_deck/` (2) | The current learning-process deck |
| | `mvp/assets/make_wordmark.py`, `rncv_wordmark.png/.svg/_white.png`, `rncv_lockup.png`, `rncv_lockup_white.png` | The final logo |

## 🟡 In use by an open ticket (66), not judged

| Ticket | Files |
|---|---|
| #4, #5 | `tools/mvp/demo.py`, `tools/mvp/pipeline_demo.py`, all 8 files in `tools/app/` (incl. untracked `check_screens.py`). `docs/explorer/` is outside the audited folders |
| #6 | All 49 files in `research/model/` (incl. untracked `rerun_v07c_v08.py`). Re-audit after #6 closes: some old `run_v0*.py` versions have no callers, others are still imported by v0.8 |
| #15 | `research/attempt_clf/attempt_clf.py`, `research/attempt_clf/crop_loss_check.py` |
| Other open work | `research/attempt_clf/clip_details_try.py`, `save_nochoke_crops.py`, `flag_back_attempts.py`, `tools/save_leg_crops.py`, `tools/mvp/blind_demo.py` |

## Documented commands

| Document | Result |
|---|---|
| `README.md` | 🟢 every link and command (`tools/app/serve.py`) points to an existing file |
| `docs/OPERATIONS.md` | 🟢 all 9 remaining script commands point to existing files, and every flag exists in its script (`--model`, `--swap-aug`, `--tag`, `--annotations`, `--crop`, `--refresh`). 🟢 Line 48 ran `archive/tools/preview/corner_preview.py`, which would not have run from there (its paths assume its original folder). Dropped on 2026-12-08 |
| `docs/CODE_TOUR.md` | 🟢 all links and the three "Run it" commands point to existing files |
| `tools/app/README.md` | 🟢 `serve.py`, `check_model.js`, `check_screens.py` exist |

Not checked: whether each command still runs from start to finish. Several need local clips or take more than 10 minutes, and the task said not to run long jobs.

## Notes: slow or confusing code (only real ones, nothing fixed)

1. **Two copies of the pose wrapper.** `src/yolo_pose_onnx.py` and `notebooks/kaggle_finetune_pose/yolo_pose_onnx.py` are identical, so a fix to one can silently miss the other. Suggestion: let `build_notebook.py` read the `src/` copy.
2. **Pose model path written out in 6 scripts.** `models/rncv_pose_v1.onnx` is hard-coded in `serve.py`, `arm_demo.py`, `blind_demo.py`, `pipeline_demo.py`, `learning_demo.py` and `learning_deck/build_assets.py` (5 if `learning_demo.py` is archived). Suggestion: one constant in `src/yolo_pose_onnx.py`.
3. **Import paths set by hand.** 47 of the 92 Python scripts in these four folders add folders to Python's search path themselves, so it is hard to see where an import comes from. Suggestion for #13 (readable scripts): one small shared helper, or a short "how imports work" note in the code tour.
4. **A dead end that looks alive.** The `extract_neck.py` docstring says `detector_v2.py` can stack its features, but nothing reads them. Suggestion: archive it (above), or add one line saying it was a dead end.
5. **Needed but undocumented.** `tools/build_report.py` (rebuilds the pilot PDF) and `tools/release_check.py` (scans the history) appear in no how-to. Suggestion: one line each in `docs/OPERATIONS.md`.

No real slowness was found in the code outside the in-flight files. The long jobs (feature extraction, demo renders) are slow because they run video models on a CPU, not because of the code.
