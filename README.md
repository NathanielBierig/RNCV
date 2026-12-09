# RNCV: what finishes a UFC rear-naked choke, and can a computer see it?

### 🥋 [Open the Finish Explorer →](https://nathanielbierig.github.io/RNCV/explorer/)

No footage, no install: it runs in your browser.

RNCV (RNC + CV) measures what makes a rear-naked choke finish in the UFC, from hand-labeled fights, and tests how much of that a computer can read from broadcast video on its own.

<img src="docs/media/oliveira_gamrot_nopixels.gif" width="640" alt="Footage-free replay of Oliveira vs Gamrot: layered pose keypoints, neck reticle and the side tab">

*Oliveira vs Gamrot, round 2, drawn only from pose keypoints, no broadcast pixels. The back-attack detector was trained without this fight. The finish chance comes from finish model v0.8b ([model spec](docs/MODEL_SPEC.md)), also fit without this fight, reading hand labels, not video: 55% with the arm under the chin, 83% once the figure-four locks and the hand hides. HP is an estimate: it runs out before the tap, so it holds at 5 until the finish.*

**[Watch the short reel](docs/media/rncv_reel.mp4)** · **[Read the pilot report (PDF)](docs/paper/RNCV_pilot_report.pdf)**

## What it's for

- **The study.** Commentators say a choke is "in deep". RNCV puts numbers on that. Each UFC choke attempt is hand-labeled (where the arm sits, the grip, the legs, the defender's hand fight) and checked against whether it finished. The analysis plan was frozen before the main data came in (a *pre-registration*), and the main test runs once, at about 150 attempts ([amendment A10](research/rnc_science/PREREG.md#a10-2026-12-09-confirmatory-sample-back-to-about-150-labeled-attempts)).
- **Can a computer see it?** The same details are read from broadcast video with *pose estimation* (finding each fighter's joints) and image models. Every piece is scored on fights it never saw.

No UFC footage is published: only labels, numbers and code.

## Features

- **Finish Explorer** — set the arm, grip, legs and hand fight, and watch the finish chance and the defender's HP (an estimate of blood flow left to the brain) from finish model v0.8b. [Open it](https://nathanielbierig.github.io/RNCV/explorer/).
- **Detector app** — a local app: drop in a clip you have and replay it with the back-attack detector's readouts ([how](tools/app/README.md)).
- **Labeler** — the browser tool used for every label: blind coding at a 2-s mark, a log of position changes, keyboard only ([tools/labeler/](tools/labeler/)).
- **Pilot report** — the first 75 attempts from 43 fights, written up ([read](docs/paper/PILOT_REPORT.md), [PDF](docs/paper/RNCV_pilot_report.pdf)).
- **Pre-registration and code book** — the frozen plan with its dated amendments ([PREREG](research/rnc_science/PREREG.md)), and what every label means ([FACTORS](research/rnc_science/FACTORS.md)).

## Quick start

- **No footage?** Open the [Finish Explorer](https://nathanielbierig.github.io/RNCV/explorer/). Nothing to install.
- **Have a clip?** Run `python -I tools/app/serve.py` and drop it in. The trained detector is in the repo; the fighter-finding pose model comes from the [pose-v1 release](https://github.com/NathanielBierig/RNCV/releases/tag/pose-v1) ([steps](tools/app/README.md#run-it-on-your-own-clip)). It was trained on UFC broadcasts only and is **untested on other footage** (gym, phone or other promotions).

## In 30 seconds

- **What lines up with finishes:** the arm under the chin (59% finished vs 40% over the jaw), a better grip (figure-four 68%, wrist pull 44%, one arm 38%), a hidden choking hand (75% vs 46%) and a flattened defender (63% vs 48%).
- **Most promising lead, not a finding:** each step up the grip ladder multiplied the odds by about ×2.1 (1.2–3.9) across all attempts, but only ×1.5 (0.7–3.4) using each round's first attempt, because attempts in one round aren't independent: earlier ones in a finish round always failed, and grips usually improved by the last one. It was named after seeing the data, so it's now a fourth hypothesis tested only on new attempts.
- **The surprise:** strong leg control didn't help any single attempt finish.
- **Timing:** finished chokes took a median 9.6 s from the start of the attempt to the tap. Failed ones lasted just as long, so time alone tells you nothing. A published study measured 9.0 s from a locked choke to unconsciousness: a different clock, so this is a rough match, not a validation.
- **Can a computer do it alone? Not yet.** It finds back attacks well above chance but raises many false positives. A "choke on" light passed its test on new fights, but on only 6 attempts, and it lights during plain back control about as often as during a real choke ([details](reports/back_control_stretches.md)). The readers for arm position and a flattened defender did not pass theirs. Current numbers: [CV results](reports/CV_RESULTS.md).
- **The honest part:** it's a pilot. The sample is small and tilted toward finishes. The confirmatory test runs once, at about 150 attempts (or on what's labeled if footage runs out), when labeling closes.

| | Status |
|---|---|
| 🟢 Works | Hand-labeled dataset with blind coding and automated QA; pre-registration with dated amendments; finish model and HP meter; replay overlay; back-attack detector on full broadcasts; picking the attacker from public stats |
| 🟡 Partly | The finish model beats a base-rate guess slightly from one snapshot, and clearly when it follows the position, but not yet a guess that knows how the rounds were picked; reading arm position from head/neck crops on known attempts (ROC-AUC 0.72, agreement κ 0.37, bar 0.4); a "choke on" light from neck crops that passed its clean new-fight test on 6 attempts (5 over the jaw) but also lights during plain back control (shown in the demo, not used in the odds) |
| 🔴 Not yet | Spotting the second a choke starts; reading grip, legs and the hand fight; the arm position and flattened-defender readers on new fights (neither passed); odds and time to a finish from video alone; edited highlight reels |

## Results (honest numbers)

All model numbers are on fights left out of training.

| Piece | Result | What it means |
|---|---|---|
| Labeled data | 119 attempt rows (2026-12-02); the pilot report covers the first 75, from 43 men's UFC fights | The pre-registered test has not been run (target ~150, [amendment A10](research/rnc_science/PREREG.md#a10-2026-12-09-confirmatory-sample-back-to-about-150-labeled-attempts)) |
| Finish model v0.8b (expert priors + labels) | Brier 0.217 at 2 s vs 0.251 for guessing the average; 0.202 vs 0.251 as the position changes. Scored on all 116 usable attempts from 60 fights. A guess that knows only how each round was picked scores 0.162, so the gain may come mostly from that sampling, not from reading positions | Following the position helps against a plain average; the 2-s snapshot alone is within noise |
| Back-attack detector | Frame ROC-AUC 0.79 (95% 0.75–0.84), 58 fights; overlaps 105 of 117 attempts where randomly placed flags would overlap ~62%; flags 41% of footage; 32% of its flags touch an attempt | Finds the back-control position broadly, not the moment the choke starts ([details](reports/CV_RESULTS.md)) |
| Arm position reader (under chin vs over jaw) | ROC-AUC 0.72 (0.57–0.84), 84 attempts, attackers held out, attempt start given by hand. From the detector's start: 63% right, against 69% for always saying "under chin" | A first hint, not a working reader ([details](reports/arm_pipeline.md)). The clean new-fight test (2026-12-08) didn't pass yet: too few attempts to settle it ([details](reports/CV_RESULTS.md#clean-new-fight-test-scored-once-2026-12-08-report)) |
| Other details from video | Grip, legs, defender's hands: near chance | Not readable yet ([earlier tests](reports/factor_pilot.md)) |
| HP meter | Only 8 of 40 finishes reached HP 0 | Fighters usually tap before going out; HP is a readable estimate, not a measurement ([details](reports/hp_check.md)) |

### The science so far

<img src="docs/media/effects_v08b.png" width="620" alt="Odds multipliers per choke factor in finish model v0.8b">

Odds multipliers in finish model v0.8b ([model spec](docs/MODEL_SPEC.md)), which blends expert estimates with the labels: ×2 means the odds of a finish double. The expert estimates were given after about 40–60 attempts had been labeled, so they aren't fully independent of the data. With the labels alone, every single-factor effect still has a range that includes "no effect". These results come from about 25 exploratory looks at 75 attempts, so some patterns will be chance. Full write-up: [pilot report](docs/paper/PILOT_REPORT.md) · [pre-registration](research/rnc_science/PREREG.md) · [code book](research/rnc_science/FACTORS.md) · [model spec](docs/MODEL_SPEC.md).

<img src="docs/media/calibration_v08b.png" width="440" align="right" alt="Calibration of finish model v0.8b on held-out fights">

On fights it never saw, attempts the model rated about 80% finished about 80% of the time. Its lowest numbers run too low: when it said about 20%, about a third finished. Scores: [model spec](docs/MODEL_SPEC.md).

<br clear="right">

## How the readouts work

- **Finish chance (attacker):** given the position visible right now (arm, grip, legs, the defender's hand fight), what share of similar UFC attempts finished? It jumps when the grip locks and drops when the defender fights the hands. There's no time ramp, because finishes don't get steadily likelier with time: after the first 5 s the rate per 5-s block stays roughly flat ([details](reports/time_curve.md)).
- **HP (defender):** an estimate of blood flow left to the brain. It drains with squeeze strength, empties after ~9 s of a full squeeze, and refills between attempts. It's an average over fighters and can run out before a fighter does, so the screens stop it at 5 until a finish (a tap or out cold).
- **Back attack detected:** the image-based detector, trained without the fight on screen.

<img src="docs/media/pantoja_asakura_panel.gif" width="315" align="right" alt="Readout panel replaying Pantoja vs Asakura">

**Example:** Pantoja vs Asakura, round 2, scored by finish model v0.8b fit without this fight. The finish chance sits near 23% while the arm is over the jaw, jumps to 90% when the figure-four locks under the chin, and dips to 88% when Asakura fights the hand again (in a locked choke that counts for half). The boxes show what decides it (gold = very helpful, purple = helpful, red = against). The readouts come from hand labels in replay; the computer can't read these positions yet.

<br clear="right">

## Try it

- **Model explorer:** open the [Finish Explorer](https://nathanielbierig.github.io/RNCV/explorer/) in your browser, set the arm, grip, legs and hand fight, and watch the finish chance and HP. No footage; runs in the page.
- **Detector app:** `python -I tools/app/serve.py` starts a local app: drop in a clip you have, and replay it with the detector's readouts ([how](tools/app/README.md)). A fresh copy of the repo can run it on your own clip: the trained detector is saved in the repo, and the fighter-finding pose model is a separate download ([steps](tools/app/README.md#run-it-on-your-own-clip)). It was trained on UFC broadcast footage only and is **untested on non-broadcast footage** (gym, phone or other promotions).
- **Labeler:** [tools/labeler/](tools/labeler/) is the browser tool used for every label: blind coding at a 2-s landmark, a position change log and keyboard-only flow.

## Repo map

| Folder | What's in it |
|---|---|
| [docs/paper/](docs/paper/) | Pilot report (markdown and PDF) |
| [research/rnc_science/](research/rnc_science/) | Pre-registration, code book, power analysis |
| [research/model/](research/model/) | Finish model, priors, validation and exploratory analyses |
| [research/attempt_clf/](research/attempt_clf/) | Back-attack detector and detail-reading experiments |
| [phase3_labels/](phase3_labels/) | `labels.csv`, fight queues, schema, QA |
| [tools/](tools/) | Labeler, demo videos, local app, clip fetching and checks |
| [src/](src/) | Pose, two-fighter tracking, referee filter |
| [reports/](reports/) | Every result as markdown ([older VICOS side experiment](reports/vicos_baseline/)) |
| [docs/](docs/) | [Roadmap](docs/ROADMAP.md), [model spec](docs/MODEL_SPEC.md), [how-tos](docs/OPERATIONS.md), [code map](docs/CODE_TOUR.md), [decision log](docs/internal/DECISIONS.md) |
| [archive/](archive/) | Parked tools and old notes |
| `data/`, `models/` | Local only (git-ignored): clips, datasets, weights |

## Setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```
On Windows, put the venv at a short path if OpenCV DLLs fail to load. Three environments are used in practice: pose and training (`requirements.txt`), tools (OpenCV, pandas, Pillow), and image features (open_clip, torch CPU). Datasets and model downloads: [docs/DOWNLOADS.md](docs/DOWNLOADS.md).

## Footage and licenses

- **UFC footage** stays on one local laptop and is never uploaded, committed or shared; only derived data is published ([footage policy](docs/FOOTAGE.md)). Public fight statistics come from ufcstats.com via the Greco1899 scrape (GPL-3.0).
- **Third-party:** VICOS CC BY-NC-SA 4.0 (Hudovernik & Skočaj, MMSports'22), YOLO11 AGPL-3.0, RTMO/MMPose/rtmlib Apache-2.0 ([full table](docs/DOWNLOADS.md)).
- **This repo:** code under [MIT](LICENSE); labels, derived data and writing under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Details: [LICENSING.md](LICENSING.md).
