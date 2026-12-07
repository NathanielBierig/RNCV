# RNCV progress (as of 2026-12-07; dated sections keep their own dates)

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

## Demo and deck (2026-12-07)
- 🟢 **Pipeline demo video, current = v5:** `data/mvp/pantoja_asakura_r2_b_v5.mp4` (local only, UFC footage), made by `tools/mvp/blind_demo.py`. About 89 s: fighters, referee, neck crop, arm position reader, back-attack detector. v2, v4 and `_launch` are older.
- 🟢 **Learning-process deck:** 16 slides on how the plan changed (hand labels, skeletons 4 of 48, raw pixels no better than guessing, compartmentalize, finish % + HP bar on Pantoja vs Asakura, next up). Source `tools/mvp/learning_deck/` (`build_assets.py` builds the stills and clip locally); open `data/mvp/learning_deck/index.html`. Local only, not an artifact (footage). Replaces the video version (`tools/mvp/learning_demo.py`, dropped as too fast).
- ⚪ Next: a conclusions deck or video, without repeating the detector and arm position reader.

## Computer vision update (2026-12-02)
- 🟡 Results by stage: [CV_RESULTS.md](../../reports/CV_RESULTS.md). Detector 0.79; arm position reader 0.72 (κ 0.37, below the bar); end to end weak.
- 🔴 Owner: label the new-fight test, [NEW_TEST_FIGHTS.md](../../phase3_labels/NEW_TEST_FIGHTS.md).
- ⚪ Then: one `arm_reader.py --new` run; pose-geometry experiment if time.

## Earlier: session notes (2026-11-01)
- 🟢 **Reels:** [footage-free](../media/rncv_reel.mp4) in the repo (dense layered bodies, `tools/mvp/reel.py`); footage version only at `data/mvp/rncv_reel_footage.mp4`, local.
- 🟡 **New leads (exploratory):** damage going in ([damage.md](../../reports/damage.md): about ×3 per 50 strikes pooled, but not sturdy inside finish-list fights), time on the neck ([time_curve.md](../../reports/time_curve.md): flat after 5 s), HP check ([hp_check.md](../../reports/hp_check.md): weak, readable estimate only).
- **Labels: 75 attempts / 43 fights**, QA clean. 23 fights left in `data/clips/to_label/`, including 7 long-control rounds ([NEXT_SESSION.md](../../archive/notes/NEXT_SESSION.md)), failure rounds first. Press C on the on-screen clock in failure rounds.
- **Pilot release (roadmap):** footage-free demo, explorer (https://claude.ai/artifact/URsMmrkWwQcGzC1EbZzecY, private), local app, README, PDF report (`docs/paper/RNCV_pilot_report.pdf`) and clean public export (`tools/make_public.py`, 0 issues) are done. Open: license choice and the decision to go public.
- **Honest science status:** with labels alone, every effect's 95% interval includes "no effect" ([labels_only.md](../../reports/labels_only.md)); the directions match coaching. Model v0.8's stronger multipliers lean on priors. Leg control: the attempt vs back-take test does not confirm "retention" yet ([back_exposures.md](../../reports/back_exposures.md)).
- **Model:** v0.8 Brier 0.244 vs 0.256 at 2 s, 0.223 as the position changes; too extreme (calibration slope 0.55), numbers kept and disclosed (MODEL_SPEC 4h).
- **Detector:** frame ROC-AUC ~0.75, catches 95% of attempts (trigger 0.40/0.25), ~0.5 false alarms/min; fails on highlight reels. New clips now store mirrored features; switch on mirrored training at ~20 clips.
- **Second-rater kit** is built (`archive/tools/second_rater/`), parked: owner says low priority.

## Fresh-eyes review (2026-10-26, concept and user-facing)
- 🟢 Done: README rewritten for outsiders (results table with honest numbers); how-tos moved to [docs/OPERATIONS.md](../OPERATIONS.md); counts reconciled; MODEL_SPEC has a "current model" box; defender gauge renamed **choke meter** on screen ("consciousness" sounded like a medical measurement).
- 🔴 Owner decisions: (1) ~~keep the name "choke meter"?~~ settled 2026-12-07: **Defender HP** (DECISIONS.md); (2) ~~show RESULT: TAP instead of 100% at the tap?~~ settled 2026-12-07: the replay shows TAP / OUT COLD / ESCAPED at the stoppage; the local app shows no result (3) a footage-free demo route for the public (label-driven stick-figure replay, own gym rolls with consent, or a private video for interviews only); (4) narrow the showcase to study + overlay, with the detector marked experimental.
- Reviewer's biggest risk: the public demo and app need UFC pixels, which can't be published. Plan B needed before going public.

## Shelved (owner, 2026-10-21)
- **MVP (clip → pose → attempt detection → overlay with a danger bar):** wait for a more concrete model (needs ~100+ labeled attempts for a learned probability).
- **Design goal for the overlay/UI:** "gnarly and sciency, colorful but minimalistic". Owner wants **several design options first** (maybe with a design plugin), later.

## Decisions
- 🟢 Direction: science-based RNC + live overlay. UFC only, men's divisions only (A1). Clips local only.
- 🟢 PREREG v1.0 frozen (`b8d817d`) + A1 (men's only) + A2 (upper_body, change log = descriptive / hazard only).
- 🟢 Code book: [FACTORS.md](../../research/rnc_science/FACTORS.md); human guide: [LABELING_GUIDE.md](../LABELING_GUIDE.md) + [picture code book](../rnc_codebook.html).

## Phase status
| Phase | Status |
|---|---|
| 1. Resource search | 🟢 |
| 2. Position classifier (VICOS) | 🟢 GBM + swap aug 0.63 macro-F1 (original keypoints); 🟡 0.47 on YOLO11m keypoints (YOLO finds both athletes in only 46% of frames) |
| 2b. Pose on UFC | ⏸️ parked: fine-tunes v1/v2 done, but both fighters are correct in only 4/48 tangled frames. The overlay uses only confident parts. |
| 3. Labeling | 🟡 119 attempt rows (2026-12-02); study target ~120 (PREREG A9). Next: the new-fight test ([NEW_TEST_FIGHTS.md](../../phase3_labels/NEW_TEST_FIGHTS.md)) |
| 4. Back-attack detection | 🟡 experimental. It is meant to spot back attacks, and it does, well above chance, but it can't pinpoint the second a choke starts. Many of its flags fall outside a labeled choke attempt; some of those are real back control that was never labeled (back-control starts, key K, were rarely logged), so the false-positive count is too high by an unknown amount. Scores: [CV_RESULTS.md](../../reports/CV_RESULTS.md) |
| 5. Finish prediction + science | 🟡 live model v0.8 (owner-approved 2026-12-03); scores and the v0.8 vs v0.7c comparison in the [MODEL_SPEC](../MODEL_SPEC.md) top box. Study waits on ~120 attempts (A9) |
| 6. Overlay | 🟡 replay demo (`tools/mvp/demo.py`): finish chance + Defender HP + grip + tracking layer |
| 7. Expansion | ⚪ |

## Tools that exist
Labeler (S/E, blind 2-s panel, X blocked view, G state changes with the current value highlighted, clock anchored to the known finish, side panel, refuses queue files, re-reads the file before saving) · labels QA · pose-on-attempts report · red/blue preview · overlay renderer · eval harness · Kaggle CLI (token set).

## Where to read more
[README](../../README.md) (how-tos) · [CODE_TOUR](../CODE_TOUR.md) · [BRIEF](BRIEF.md) · [HUMAN_TASKS](HUMAN_TASKS.md) · [research/referee/](../../archive/research/referee/) · [research/pose_sweep/FINDINGS.md](../../archive/research/pose_sweep/FINDINGS.md)
