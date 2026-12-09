# RNCV code map: what to learn, in order (2026-12-02)

A guided reading order for the code, for readers who know Python; no computer-vision background assumed. Read the files in this order. Current results:
[reports/CV_RESULTS.md](../reports/CV_RESULTS.md).

```
fight video ──> find people, drop referee ──> image "fingerprint" per frame ──> back-attack detector
                          │
                          └─> crop around the heads ──> fingerprint ──> arm position reader (under chin / over jaw)
```

Words: a **pose model** marks body points in an image. **CLIP** is a ready-made network that turns an image into a list
of numbers (a fingerprint). **Logistic regression** is the small model that learns from those numbers. **Leave one
out** means a fight (or attacker) is always scored by a model that never saw it.

| Stop | File | What it does | Ask yourself |
|---|---|---|---|
| 1 | [labels.csv](../phase3_labels/labels.csv), [LABEL_SCHEMA.md](../phase3_labels/LABEL_SCHEMA.md), [tools/labeler/](../tools/labeler/) | One row per choke attempt; the tool that made them | What is the "2-second landmark", and why code before seeing the ending? |
| 2 | [src/yolo_pose_onnx.py](../src/yolo_pose_onnx.py), [src/referee.py](../src/referee.py) | Boxes and body points; drop the referee | How can it tell a referee from a fighter? |
| 3 | [attempt_clf.py](../research/attempt_clf/attempt_clf.py) | Video to cached fingerprints, 2 per second | Why cache them? |
| 4 | [detector_v2.py](../research/attempt_clf/detector_v2.py) | Adds the last few seconds of context, then scores each frame | What does ROC-AUC measure? |
| 5 | [detector_events.py](../research/model/detector_events.py), [detector_live.py](../tools/mvp/detector_live.py) | Turns frame scores into alerts (on/off thresholds) | Why two thresholds? |
| 6 | [save_neck_crops.py](../tools/save_neck_crops.py), [factor_neck.py](../research/attempt_clf/factor_neck.py) | Head/neck crops and their fingerprints | Why crop? |
| 7 | [arm_reader.py](../research/attempt_clf/arm_reader.py) | The frozen arm position reader, its checks and report | What do the shuffled-label check and the freeze protect against? |
| 8 | [arm_demo.py](../tools/mvp/arm_demo.py), [score_demo.py](../tools/mvp/score_demo.py) | Detector plus reader on a held-out fight, scored on screen | Why is end to end worse than each part? |
| 9 | [learning_curve.py](../research/attempt_clf/learning_curve.py) | Would more data help? | What would a flat curve mean? |

## Run it
Use the venv that has `open_clip`, OpenCV, onnxruntime and scikit-learn. All from the repo root.

| Command | Gives |
|---|---|
| `python -I research/attempt_clf/arm_reader.py` | `reports/arm_reader.md` (about 1 min) |
| `python -I research/attempt_clf/detector_v2.py` | detector scores, printed |
| `python -I tools/mvp/score_demo.py` | scored video in `data/mvp/`, local only (more than 10 min) |

## Side track: the science (separate from computer vision)
[PREREG.md](../research/rnc_science/PREREG.md) (the plan), [FACTORS.md](../research/rnc_science/FACTORS.md) (code book),
[prereg_analysis.py](../research/rnc_science/prereg_analysis.py) (the study's main test, written in advance: it checks the
arm, legs and two-on-one hypotheses once, after labeling closes; until then it only runs on made-up practice data), and
the finish model: [state_model.py](../research/model/state_model.py) holds the shared math. The current version (v0.8b) is
set up by `setup()` in [run_v07_coach.py](../research/model/run_v07_coach.py), and
[export_model.py](../tools/app/export_model.py) writes it to `model.json` for the app and the explorer.

## Skip on a first pass
`archive/`, the older `research/model/run_v0*.py` versions (some are still imported, so they stay) and `notebooks/`.
