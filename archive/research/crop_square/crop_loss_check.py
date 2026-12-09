"""How much of each fighter crop does CLIP's preparation cut off? (issue #15, step 1; read-only)

CLIP (ViT-B-32) prepares an image by resizing its short side to 224 and keeping only the middle 224x224
square, so the long side of a crop loses 1 - short/long of its length (half at each end). This script
re-runs the detector's own fighter-crop step (attempt_clf.pair_crop, same pose model and thresholds) on the
frames the detector uses, records each crop's shape, and checks with the pose keypoints whether a head
(nose/eyes/ears) or an arm point (elbows/wrists) falls outside the kept square.

Frames: every INSIDE_EVERY-th frame inside a labeled attempt and every OUTSIDE_EVERY-th frame outside, for the clips whose
video is still in data/clips/. Nothing in data/attempt_clf/ is written. Output (git-ignored, footage-derived
thumbnails stay local): data/crop_loss/frames.csv and data/crop_loss/thumbs/ (inside-attempt frames only,
kept square drawn).

    python -I archive/research/crop_square/crop_loss_check.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # archived in archive/research/crop_square/
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
sys.path.insert(0, str(ROOT / "src"))
import attempt_clf as ac  # noqa: E402
from yolo_pose_onnx import YoloPoseOnnx  # noqa: E402

OUT = ROOT / "data/crop_loss"
INSIDE_EVERY, OUTSIDE_EVERY = 2, 16   # the laptop CPU is shared: a sample is enough for the spread
KP_CONF = 0.5
HEAD, ARMS = [0, 1, 2, 3, 4], [7, 8, 9, 10]


class Recorder:
    """Wraps the pose model so pair_crop runs unchanged while the keypoints it discards are kept."""
    def __init__(self, det):
        self.det, self.kps, self.sc = det, None, None

    def __call__(self, frame, **kw):
        self.kps, self.sc = self.det(frame, **kw)
        return self.kps, self.sc

    @property
    def last_boxes(self):
        return self.det.last_boxes


def crop_origin(frame, crop):
    """pair_crop returns a slice (a view) of the frame: recover its top-left corner from the memory offset."""
    if crop is frame:
        return 0, 0
    off = crop.ctypes.data - frame.ctypes.data
    return off // frame.strides[0], (off % frame.strides[0]) // frame.strides[1]


def pile(boxes):
    """Same rule as pair_crop: the boxes that overlap the top-scoring box."""
    if not len(boxes):
        return []
    top = boxes[0]
    return [i for i, x in enumerate(boxes) if not (x[2] < top[0] or x[0] > top[2] or x[3] < top[1] or x[1] > top[3])]


def kept_square(w, h):
    """Kept region in crop pixels after resize-short-side + center-crop: (x0, y0, x1, y1)."""
    s = min(w, h)
    return (w - s) / 2, (h - s) / 2, (w + s) / 2, (h + s) / 2


def lost(kps, sc, people, ox, oy, sq, w, h, idx):
    """Per person among the pile: confident points of a body part that lie inside the crop, and how many of
    them fall outside the kept square. Returns (people with the part seen, people with ALL of it cut,
    points seen, points cut)."""
    seen = gone = pts = pts_cut = 0
    for p in people:
        xy = kps[p, idx] - [ox, oy]
        ok = (sc[p, idx] >= KP_CONF) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        if not ok.any():
            continue
        xy = xy[ok]
        out = (xy[:, 0] < sq[0]) | (xy[:, 0] > sq[2]) | (xy[:, 1] < sq[1]) | (xy[:, 1] > sq[3])
        seen += 1; gone += int(out.all()); pts += len(xy); pts_cut += int(out.sum())
    return seen, gone, pts, pts_cut


def thumb(crop, sq, kps, sc, people, ox, oy, path):
    img = crop.copy()
    cv2.rectangle(img, (int(sq[0]), int(sq[1])), (int(sq[2]) - 1, int(sq[3]) - 1), (0, 255, 0), 3)
    for p in people:
        for j, col in ((HEAD, (0, 0, 255)), (ARMS, (255, 128, 0))):
            for k in j:
                if sc[p, k] >= KP_CONF:
                    cv2.circle(img, (int(kps[p, k, 0] - ox), int(kps[p, k, 1] - oy)), 5, col, -1)
    f = 480 / max(img.shape[:2])
    cv2.imwrite(str(path), cv2.resize(img, None, fx=f, fy=f) if f < 1 else img, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    d = np.load(ROOT / "data/attempt_clf/feats_crop.npz")
    names = list(d["names"])
    det = Recorder(YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx"))
    clips = ac.clips_and_windows()
    (OUT / "thumbs").mkdir(parents=True, exist_ok=True)
    cols = ["clip", "fight", "t", "inside", "fallback", "frame_w", "frame_h", "crop_w", "crop_h", "cut",
            "head_seen", "head_gone", "head_pts", "head_pts_cut", "arm_seen", "arm_gone", "arm_pts", "arm_pts_cut"]
    rows, missed = [], 0
    for name in sorted(clips):
        if name not in names or not ac.clip_path(name).exists():
            continue
        m = d["clip"] == names.index(name)
        want = {round(float(t), 3): int(y) for t, y in zip(d["t"][m], d["y"][m])}
        seen, n0 = [0, 0], len(rows)
        cap = cv2.VideoCapture(str(ac.clip_path(name)))
        step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / ac.SAMPLE_FPS)))
        i = 0
        for lo, hi in ac.spans_to_extract(clips[name]):     # same frame walk as attempt_clf._extract_new
            if lo > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > hi:
                    break
                if i % step == 0 and t >= lo and round(t, 3) in want:
                    y = want.pop(round(t, 3))
                    seen[y] += 1
                    if seen[y] % (INSIDE_EVERY if y else OUTSIDE_EVERY) == 1:
                        _, f = cap.retrieve()
                        g = ac.pair_crop(det, f)
                        oy, ox = crop_origin(f, g)
                        h, w = g.shape[:2]
                        sq = kept_square(w, h)
                        people = pile(det.last_boxes)
                        hd = lost(det.kps, det.sc, people, ox, oy, sq, w, h, HEAD)
                        am = lost(det.kps, det.sc, people, ox, oy, sq, w, h, ARMS)
                        rows.append([name, clips[name]["fight"], round(t, 3), y, int(g is f), f.shape[1], f.shape[0],
                                     w, h, round(1 - min(w, h) / max(w, h), 4), *hd, *am])
                        if y:
                            thumb(g, sq, det.kps, det.sc, people, ox, oy, OUT / "thumbs" / f"{name}_{t:08.2f}.jpg")
                i += 1
        cap.release()
        missed += len(want)
        print(f"{name}: {len(rows) - n0} frames measured, {len(want)} cached frames not matched", flush=True)
    with open(OUT / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([cols] + rows)
    print(f"done: {len(rows)} frames, {missed} cached frames not matched -> {OUT / 'frames.csv'}")


if __name__ == "__main__":
    main()
