"""A referee-proof fighter crop without throwing people out by looks: the 'group of touching people' rule.
(Follow-up to issue #15; measurement only, the detector is not changed.)

Old rule = attempt_clf.pair_crop: start from the most confident person, add people who overlap them.
Group rule:
  1. drop crowd (box under 15% of the largest) and junk skeletons (two_fighters.implausible)
  2. link two people if their boxes overlap or the gap is under GAP x the taller one's height
  3. take the biggest linked group of 2+ people (ties: larger total box area); a lone person is ignored
     when such a group exists, so a referee standing apart drops out
  4. no group of 2+: take the single person who looks least like the referee (src/referee.py skin share,
     used only as a tie-break here)
Crop = union of the chosen people's boxes, same 25% margin as the detector.

Same 594 frames as referee_crop_check.py. Pose detections are cached in data/crop_loss/dets/ so later rules
can be tried without re-running the pose model. Output (git-ignored): data/crop_loss/group_check.csv and
data/crop_loss/group_pairs/ (whole frame: old crop red, group crop green).

    python -I archive/research/crop_square/group_crop_check.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import referee_crop_check as rc  # noqa: E402  (sets up the repo paths)
import crop_loss_check as cl  # noqa: E402
import two_fighters as tf  # noqa: E402
from referee import referee_score  # noqa: E402
from yolo_pose_onnx import YoloPoseOnnx  # noqa: E402
import attempt_clf as ac  # noqa: E402

ROOT = rc.ROOT
OUT = ROOT / "data/crop_loss"
GAP = 0.15


def linked(a, b):
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return np.hypot(gx, gy) <= GAP * max(a[3] - a[1], b[3] - b[1])


def group_rule(frame, kps, sc, boxes):
    """-> (chosen indices, how: 'group' | 'single' | 'none')"""
    n = len(boxes)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cand = [i for i in range(n) if area[i] >= 0.15 * area.max() and not tf.implausible(kps[i], sc[i])]
    if not cand:
        return [], "none"
    comp, seen = [], set()
    for i in cand:                              # connected groups of linked people
        if i in seen:
            continue
        stack, g = [i], []
        seen.add(i)
        while stack:
            j = stack.pop(); g.append(j)
            for k in cand:
                if k not in seen and linked(boxes[j], boxes[k]):
                    seen.add(k); stack.append(k)
        comp.append(g)
    groups = [g for g in comp if len(g) >= 2]
    if groups:
        return max(groups, key=lambda g: (len(g), area[g].sum())), "group"
    best = min(cand, key=lambda i: referee_score(frame, kps[i], sc[i]))
    return [best], "single"


def frames_and_dets():
    """The 594 frames of referee_crop_check (same seed and order); pose run once, cached per frame."""
    rng = np.random.default_rng(0)
    d = list(csv.DictReader(open(OUT / "frames.csv", encoding="utf-8")))
    tall = [r for r in d if int(r["crop_h"]) > int(r["crop_w"]) and r["fallback"] == "0"]
    other = [r for r in d if r["inside"] == "1" and int(r["crop_h"]) <= int(r["crop_w"]) and r["fallback"] == "0"]
    ctrl = [other[i] for i in rng.choice(len(other), 150, replace=False)]
    todo = sorted([(r, "tall") for r in tall] + [(r, "control") for r in ctrl], key=lambda x: (x[0]["clip"], float(x[0]["t"])))
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    (OUT / "dets").mkdir(parents=True, exist_ok=True)
    cap, cur, pos = None, None, -1e9
    for r, group in todo:
        t = float(r["t"])
        if r["clip"] != cur:
            cap = cv2.VideoCapture(str(ac.clip_path(r["clip"]))); cur, pos = r["clip"], -1e9
        if not (0 <= t - pos < 5):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - 0.5) * 1000)
        f = None
        while True:
            ok, g = cap.read()
            if not ok:
                break
            pos, f = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, g
            if pos >= t - 0.02:
                break
        if f is None:
            continue
        cache = OUT / "dets" / f"{r['clip']}_{t:08.2f}.npz"
        if cache.exists():
            c = np.load(cache); kps, sc, boxes = c["kps"], c["sc"], c["boxes"]
        else:
            kps, sc = det(f, nms_thr=0.65, score_thr=0.25); boxes = det.last_boxes
            np.savez_compressed(cache, kps=kps, sc=sc, boxes=boxes)
        yield r, group, f, kps, sc, boxes


def main():
    (OUT / "group_pairs").mkdir(parents=True, exist_ok=True)
    rows = []
    for r, group, f, kps, sc, boxes in frames_and_dets():
        if not len(boxes):
            continue
        pile = cl.pile(boxes)
        idx, how = group_rule(f, kps, sc, boxes)
        old = rc.union_crop(f, [boxes[i] for i in pile])
        new = rc.union_crop(f, [boxes[i] for i in idx]) if idx else old
        iou = rc.cl_iou(old, new)
        rows.append([r["clip"], r["t"], r["inside"], group, len(boxes), len(pile), len(idx), how, round(iou, 3)])
        if iou < 0.7:
            rc.save_pair(f, old, new, OUT / "group_pairs" / f"{group}_{r['clip']}_{float(r['t']):08.2f}.jpg")
    with open(OUT / "group_check.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["clip", "t", "inside", "group", "people", "old_pile", "new_n", "how", "iou_old_new"]] + rows)
    print(f"done: {len(rows)} frames -> {OUT / 'group_check.csv'}")


if __name__ == "__main__":
    main()
