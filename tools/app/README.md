# Test the detector (local app)

Drop a UFC clip, and the real back-attack detector analyses it. Then play it back with the readouts: detector status, finish chance, defender HP with an estimate of the seconds of air left, and the factor boxes. HP stops at 5 until a finish, since it's an estimate and some fighters keep going on empty (a small "running on empty" shows next to the number). For a labeled clip (its file name is in `phase3_labels/labels.csv`), the app reads how each attempt ended from the labels, as the replay does: at a labeled tap, ref stop or knockout HP goes to 0. Clips that aren't labeled (your own, the test pool) have no ending to read, so HP stays at 5 or above. Everything runs on your laptop. Clips go to `data/app_uploads/` (git-ignored) and nothing is uploaded anywhere.

```bash
python -I tools/app/serve.py
```
Then open http://localhost:8765. It uses the image-features environment (open_clip, torch, onnxruntime, scikit-learn, OpenCV) and the fine-tuned pose model in `models/` for the fighter crop. On the owner's laptop it retrains the detector at startup from the cached features in `data/attempt_clf/` (git-ignored); anywhere else it loads the saved detector, `detector_weights.json`.

## Run it on your own clip

**Untested on non-broadcast footage.** The detector learned from full-round UFC broadcasts only. Gym video, phone video, other promotions and edited highlights may not work at all (it never fired on a highlight reel, below).

1. Clone the repo and make a Python 3.12 environment. On Windows, keep its path short (e.g. `%USERPROFILE%\.venvs\rncv-app`): OpenCV can fail to load from a long path.
2. `pip install -r tools/app/requirements.txt` (torch is the big one; the CPU-only build is enough).
3. Download the fighter-finding pose model, `rncv_pose_v1.onnx` (about 80 MB), from the [pose-v1 release](https://github.com/NathanielBierig/RNCV/releases/tag/pose-v1) into a `models/` folder at the repo root. It's YOLO11s-pose fine-tuned on the VICOS BJJ images (no UFC footage); licenses: AGPL-3.0 (YOLO11) and CC BY-NC-SA 4.0 (VICOS data), so non-commercial use only.
4. `python -I tools/app/serve.py`, open http://localhost:8765 and drop in a clip you have the right to use. The first run also downloads the CLIP ViT-B-32 image model (about 600 MB). Your clip is copied to `data/app_uploads/` on your own machine and goes nowhere else.

What to expect: a few minutes of CPU work (estimate) for each 2-minute window, then a timeline of how sure the detector is that a back attack is on. It flags a lot: about 41% of footage, about 0.58 false positives per minute, and it can't tell the second the choke starts. The finish chance and HP come from your own key presses, not from the video. The saved detector (`detector_weights.json`, CC BY-NC 4.0, made by `export_detector.py`) holds only about 2,000 learned numbers, nothing a clip can be rebuilt from.

- **Detector:** detector v2 (`research/attempt_clf/detector_v2.py`), trained once at startup on every labeled fight. It analyses **2 minutes** from where you are in the video (clips of 2 minutes or less are analysed whole), so a long video never costs more than that. It turns on above 0.40 and off after 2 s below 0.25 (the owner prefers extra flags to misses). [scores: first table in CV_RESULTS](../../reports/CV_RESULTS.md#computer-vision-results-by-stage-2026-12-02).
- **"Last few seconds" step:** with each frame, the detector also sees the past 2–4 seconds of picture. This helped on 19 fights (0.70 → 0.74) but makes no difference on 58 (0.79 either way). It stays for now. On the new-fight test it stays only if it scores clearly higher, otherwise it's removed ([decision 2026-12-07](../../docs/internal/DECISIONS.md)).
- **Test pool** (`data/clips/test_pool/`): 1–2 minute clips of fights **never used for training**, e.g. pre-2018 fights outside the study window (Diaz vs McGregor 1, UFC 196). They show up as one-click demos.
  - **Diaz vs McGregor 1** (full broadcast, 2-min cut): detector peak 0.78 as Diaz takes the back, 13 s before the tap.
  - **Demian Maia top finishes** (UFC highlight reel, first 2 min, pre-2018): the detector **never fires** (mean score 0.25, nothing above 0.55) despite several back-take chokes. A highlight reel's fast cuts and close-ups don't look like the full-round broadcasts it was trained on. This is an honest limit: it doesn't carry over to edited highlights yet.
- **Your keys drive the finish model:** `1` arm, `2` grip, `3` legs, `4` 2-on-1, `5` hand hidden, `6` flattened, `7` chin tucked (each cycles through its values, then "unknown"), `S`/`E` attempt start/end, `R` reset. The finish model and HP are model v0.8, exported by `export_model.py` to `model.json`. `node tools/app/check_model.js` checks the browser port against Python. `python -I tools/app/check_screens.py` checks that the replay, this app and the explorer all show the Python model's finish chance and the same HP floor.
- **Honest limits:** the computer can't see the factors yet (reports/factor_pilot.md), so they come from you. The detector finds back attacks well above chance, but not the exact second the choke starts ([scores: first table in CV_RESULTS](../../reports/CV_RESULTS.md#computer-vision-results-by-stage-2026-12-02)).
