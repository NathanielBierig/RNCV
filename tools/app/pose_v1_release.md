# Release `pose-v1`: the fighter-finding pose model (release notes)

These are the notes for the GitHub release `pose-v1`, which holds one file, `rncv_pose_v1.onnx` (84 MB). `tools/app/serve.py` uses it to find the two fighters and crop around them before the detector looks at the frame. See `tools/app/README.md`, "Run it on your own clip".

- **What it is:** YOLO11m-pose (Ultralytics), fine-tuned to find both people when they are tangled on the ground, and exported to ONNX so it runs on a CPU with `onnxruntime`. It gives 17 COCO keypoints per person.
- **Trained on (no UFC footage):** Harmony4D grappling and MMA sequences, plus VICOS BJJ images. It was trained once on Kaggle (2026-10-20, 640 px, time limit 4 hours) with `notebooks/kaggle_finetune_pose/` (step by step: `docs/KAGGLE_FINETUNE.md`). Scores: `reports/pose_attempts_finetuned.md`.
- **Licenses:** the model is a modified version of YOLO11 weights (**AGPL-3.0**). It was trained partly on VICOS data (**CC BY-NC-SA 4.0**), so use it for non-commercial work only and keep the same license. Harmony4D is MIT. The code that trained it is in this repository (`notebooks/kaggle_finetune_pose/`).
- **Credit:**
  - VICOS BJJ dataset: Hudovernik & Skočaj, MMSports'22.
  - Harmony4D: Khirodkar, Song, Cao, Luo & Kitani, arXiv:2410.20294 (2024).
  - YOLO11: Ultralytics.
- **SHA-256:** `807e519e62af4682302e2901e6029d141c6520145a319ad230545c57a4fbf500`
- **Limits:** in labeled UFC choke attempts it often loses one fighter. In some attempts it tracks both in only 0–54% of frames ([coverage table](https://github.com/NathanielBierig/RNCV/blob/main/reports/pose_attempts_finetuned.md)).
