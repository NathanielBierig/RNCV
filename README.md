# RNCV: what finishes a UFC rear-naked choke, and can a computer see it?

### 🥋 [Open the Finish Explorer →](https://nathanielbierig.github.io/RNCV/explorer/)

No footage, no install: it runs in your browser.

RNCV (RNC + CV) measures what makes a rear-naked choke finish in the UFC, from hand-labeled fights, and tests how much of that a computer can read from broadcast video on its own.

<img src="docs/media/oliveira_gamrot_nopixels.gif" width="640" alt="Footage-free replay of Oliveira vs Gamrot: layered pose keypoints, neck reticle and the side tab">

*Oliveira vs Gamrot, round 2, drawn only from pose keypoints, no broadcast pixels. The back-attack detector was trained without this fight. The finish chance comes from finish model v0.8b ([model spec](docs/MODEL_SPEC.md)), also fit without this fight, reading hand labels, not video: 10% while it's a one-arm choke over the jaw, 64% once the figure-four locks under the chin. HP is an estimate of the air left; Gamrot tapped with it at 19.*

**[Read the final report](docs/paper/FINAL_REPORT.md)** · **[Read the pilot report (PDF)](docs/paper/RNCV_pilot_report.pdf)**

## What it's for

- **The study.** Commentators say a choke is "in deep". RNCV puts numbers on that. Each UFC choke attempt is hand-labeled (where the arm sits, the grip, the legs, the defender's hand fight) and checked against whether it finished. The analysis plan was frozen before the main data came in (a *pre-registration*), and the main test ran once, after labeling closed at 154 labeled attempts ([results](reports/prereg_analysis.md)).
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

- **The arm under the chin wins:** it goes with about **×3.5** the odds of a finish (95% range 1.3–10.4), as predicted before any labeling. This is the pre-registered test's main result, after a dated correction that removed duplicated attempts (×3.9 as first run; [results](reports/prereg_analysis.md)).
- **A better grip finishes more:** on the grip ladder (one arm → a two-hand grip such as the wrist pull → figure-four), each step up went with about **×6.4** the odds (2.4–22.4). It was tested only on the 50 attempts labeled after the idea was written down.
- **The surprise:** strong leg control and the defender's two-on-one gave no clear answer either way (inconclusive, too little data).
- **Timing:** finished chokes took a median 9.6 s from the start of the attempt to the tap. Failed ones lasted just as long, so time alone tells you nothing. A published study measured 9.0 s from a locked choke to unconsciousness: a different clock, so this is a rough match, not a validation.
- **Can a computer do it alone? Not yet.** It finds back attacks well above chance but raises many false positives. A "choke on" light passed its first test on new fights (6 of 6 attempts) but failed the second (3 of 7); over both it caught 9 of 13. It also lights during plain back control about as often as during a real choke ([details](reports/back_control_stretches.md)). The readers for arm position and a flattened defender passed neither test. Current numbers: [CV results](reports/CV_RESULTS.md).
- **The honest part:** the sample is small and tilted toward finishes (154 labeled attempts, 148 after removing 6 labeled twice; 78 in the main test). The planned honest base finish rate couldn't be measured: only 2 of the randomly drawn fights had video.

| | Status |
|---|---|
| 🟢 Works | Hand-labeled dataset with blind coding and automated QA; pre-registration with dated amendments; finish model and HP meter; replay overlay; back-attack detector on full broadcasts; picking the attacker from public stats |
| 🟡 Partly | The finish model beats a plain-average guess, but only ties a guess that knows how the rounds were picked; reading arm position from head/neck crops on known attempts (ROC-AUC 0.72, agreement κ 0.37, bar 0.4); a "choke on" light from neck crops that passed its first clean new-fight test (6 attempts) and failed its second (7 attempts; 9 of 13 caught over both), and also lights during plain back control (shown in the demo, not used in the odds) |
| 🔴 Not yet | Spotting the second a choke starts; reading grip, legs and the hand fight; the arm position and flattened-defender readers on new fights (neither passed); odds and time to a finish from video alone; edited highlight reels |

## Results (honest numbers)

All model numbers are on fights left out of training.

| Piece | Result | What it means |
|---|---|---|
| Labeled data | 154 labeled attempts from 75 men's UFC fights (labeling closed 2026-12-09), 148 after removing 6 labeled twice; the pilot report covers the first 75 | The pre-registered test ran once: arm under the chin supported, grip ladder supported, legs and two-on-one inconclusive ([results](reports/prereg_analysis.md)) |
| Finish model v0.8b (expert priors + labels) | Brier 0.208 at the 2-s mark and 0.195 averaged over every second, vs 0.246 for guessing the average. Scored on the 142 usable attempts from 74 fights. A guess that knows only how each round was picked scores 0.190, a tie, so the gain may come from that sampling, not from reading positions | Better than a plain average, from the 2-s snapshot and as the position changes ([numbers](docs/MODEL_SPEC.md)) |
| Back-attack detector | Frame ROC-AUC 0.79 (95% 0.75–0.84), 58 fights; overlaps 105 of 117 attempts where randomly placed flags would overlap ~62%; flags 41% of footage; 32% of its flags touch an attempt | Finds the back-control position broadly, not the moment the choke starts ([details](reports/CV_RESULTS.md)) |
| Arm position reader (under chin vs over jaw) | ROC-AUC 0.72 (0.57–0.84), 84 attempts, attackers held out, attempt start given by hand. From the detector's start: 63% right, against 69% for always saying "under chin" | Not a working reader: on 25 attempts from new fights (two clean tests) it scored 0.51, chance ([details](reports/CV_RESULTS.md#both-clean-tests-together-descriptive-not-a-new-passfail)) |
| Other details from video | Grip, legs, defender's hands: near chance | Not readable yet ([earlier tests](reports/factor_pilot.md)) |

### The science so far

<img src="docs/media/effects_v08b.png" width="620" alt="Odds multipliers per choke factor in finish model v0.8b">

Odds multipliers in finish model v0.8b ([model spec](docs/MODEL_SPEC.md)), which blends expert estimates with the labels: ×2 means the odds of a finish double. The expert estimates were given after about 40–60 attempts had been labeled, so they aren't fully independent of the data. These multipliers are the model's, not the study's: the study's own answers are the pre-registered results above ([results](reports/prereg_analysis.md)). Full write-up: [pilot report](docs/paper/PILOT_REPORT.md) · [pre-registration](research/rnc_science/PREREG.md) · [code book](research/rnc_science/FACTORS.md) · [model spec](docs/MODEL_SPEC.md).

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
| [docs/paper/](docs/paper/) | [Final report](docs/paper/FINAL_REPORT.md), and the earlier pilot report (markdown and PDF) |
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
