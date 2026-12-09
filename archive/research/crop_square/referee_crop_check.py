"""Does the detector's fighter crop sometimes hold only the referee, and would the two-fighter picker fix it?
(Follow-up to issue #15; measurement only, the detector is not changed.)

Old rule = attempt_clf.pair_crop: start from the most confident person box, add boxes that overlap it.
New rule = src/two_fighters.select (drops crowd, junk skeletons and referee-looking people by skin share,
then keeps the most-overlapping pair) + a closeness check (the two must overlap or be less than half a
body height apart). Crop = union of the kept people's boxes, same 25% margin.

Frames: from data/crop_loss/frames.csv (step 1 of #15), every tall crop (where the referee-only crops showed
up) plus a random 150 other frames inside attempts as a control. One pose run per frame; both rules use it.
Output (git-ignored): data/crop_loss/referee_check.csv and data/crop_loss/ref_pairs/ (old | new crops).

    python -I archive/research/crop_square/referee_crop_check.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt_clf as ac  # noqa: E402
import crop_loss_check as cl  # noqa: E402
import two_fighters as tf  # noqa: E402
from referee import referee_score  # noqa: E402
from yolo_pose_onnx import YoloPoseOnnx  # noqa: E402

OUT = ROOT / "data/crop_loss"
PAD = 0.25


def union_crop(frame, boxes):
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    return (int(max(0, x0 - PAD * w)), int(max(0, y0 - PAD * h)), int(min(W, x1 + PAD * w)), int(min(H, y1 + PAD * h)))


def close(a, b):
    """Boxes overlap, or the gap between them is under half the taller person's height."""
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return np.hypot(gx, gy) < 0.5 * max(a[3] - a[1], b[3] - b[1])


def new_rule(frame, kps, sc, boxes):
    """Indices kept by two_fighters.select (matched back to the pose boxes) and whether the pair is close."""
    kept_k, _, _, counts = tf.select(kps, sc, frame)
    idx = [next(i for i in range(len(kps)) if np.array_equal(kps[i], k)) for k in kept_k]
    pair_close = len(idx) == 2 and close(boxes[idx[0]], boxes[idx[1]])
    return idx, pair_close


def main():
    rng = np.random.default_rng(0)
    d = list(csv.DictReader(open(OUT / "frames.csv", encoding="utf-8")))
    tall = [r for r in d if int(r["crop_h"]) > int(r["crop_w"]) and r["fallback"] == "0"]
    other = [r for r in d if r["inside"] == "1" and int(r["crop_h"]) <= int(r["crop_w"]) and r["fallback"] == "0"]
    ctrl = [other[i] for i in rng.choice(len(other), 150, replace=False)]
    todo = [(r, "tall") for r in tall] + [(r, "control") for r in ctrl]
    todo.sort(key=lambda x: (x[0]["clip"], float(x[0]["t"])))
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    (OUT / "ref_pairs").mkdir(parents=True, exist_ok=True)
    rows, cap, cur, pos = [], None, None, -1e9
    for r, group in todo:
        t = float(r["t"])
        if r["clip"] != cur:
            cap = cv2.VideoCapture(str(ac.clip_path(r["clip"]))); cur, pos = r["clip"], -1e9
        if not (0 <= t - pos < 5):                     # far ahead: seek; close: read forward
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - 0.5) * 1000)
        f = None
        while True:
            ok, g = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            f = g
            if pos >= t - 0.02:
                break
        if f is None:
            continue
        kps, sc = det(f, nms_thr=0.65, score_thr=0.25)
        boxes = det.last_boxes
        if not len(boxes):
            continue
        pile = cl.pile(boxes)
        ref = [referee_score(f, kps[i], sc[i]) for i in range(len(kps))]
        ref_like = [s > tf.REF_THR for s in ref]
        old_ref_only = all(ref_like[i] for i in pile)
        old_has_ref = any(ref_like[i] for i in pile)
        idx, pair_close = new_rule(f, kps, sc, boxes)
        old = union_crop(f, [boxes[i] for i in pile])
        new = union_crop(f, [boxes[i] for i in idx]) if idx else None
        iou = cl_iou(old, new) if new else 0.0
        rows.append([r["clip"], t, r["inside"], group, len(boxes), len(pile), int(old_ref_only), int(old_has_ref),
                     len(idx), int(pair_close), round(iou, 3)])
        if old_ref_only or (new and iou < 0.5) or not idx:
            save_pair(f, old, new, OUT / "ref_pairs" / f"{group}_{r['clip']}_{t:08.2f}.jpg")
    cols = ["clip", "t", "inside", "group", "people", "old_pile", "old_ref_only", "old_has_ref",
            "new_kept", "new_pair_close", "iou_old_new"]
    with open(OUT / "referee_check.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([cols] + rows)
    print(f"done: {len(rows)} frames -> {OUT / 'referee_check.csv'}")


def cl_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def save_pair(f, old, new, path):
    """Whole frame, small, with the old crop in red and the new crop in green."""
    img = f.copy()
    cv2.rectangle(img, old[:2], old[2:], (0, 0, 255), 6)
    if new:
        cv2.rectangle(img, new[:2], new[2:], (0, 255, 0), 3)
    cv2.imwrite(str(path), cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
