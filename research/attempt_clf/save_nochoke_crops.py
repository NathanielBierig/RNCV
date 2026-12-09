"""Save neck crops from no-choke footage, as negatives for a "choke on" light (reports/clip_choke_start.md, Part 2).

    python -I research/attempt_clf/save_nochoke_crops.py

For each labeled clip still on disk: the watched stretch (120 s before the first labeled attempt to 30 s after the
last, the same rule as attempt_clf.py), at 1 frame per second, skipping start - 3 s to end + 3 s of every attempt.
Same crop as tools/save_neck_crops.py (fine-tuned pose model, referee dropped, square around the fighters' heads).
Each frame also gets a back-control flag from src/back_rule.py (default thresholds, no training).
Saved to data/crops_neg/<clip>/<seconds>.jpg with index.csv (file, t, back, n_fighters).
UFC pixels: LOCAL ONLY (data/ is git-ignored), never uploaded.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
FPS_OUT, BEFORE, AFTER, BUF, SIZE, REF_THR = 1.0, 120.0, 30.0, 3.0, 224, 0.6


def main():
    import attempt_clf as ac
    from back_rule import DEFAULT, apply_rule, pair_geometry
    from referee import referee_score
    from save_neck_crops import neck_square
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8"))]
    by = {}
    for r in rows:
        by.setdefault(r["video_url"], []).append(r)
    for name, rs in sorted(by.items()):
        path = ac.clip_path(name)
        out = ROOT / "data/crops_neg" / name
        if not path.exists() or (out / "index.csv").exists() or any("compilation" in r["notes"] for r in rs):
            continue
        att = [(float(r["video_time_start"]), float(r["video_time_end"])) for r in rs]
        lo, hi = max(0.0, min(a for a, _ in att) - BEFORE), max(b for _, b in att) + AFTER
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
        idx, nxt = [], lo
        while True:
            ok = cap.grab()
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not ok or t > hi:
                break
            if t < nxt:
                continue
            nxt = t + 1 / FPS_OUT
            if any(a - BUF <= t <= b + BUF for a, b in att):
                continue
            _, f = cap.retrieve()
            k, s = det(f, nms_thr=0.65, score_thr=0.25)
            b = det.last_boxes
            fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= REF_THR]
            if not fighters:
                continue
            top = b[fighters[0]]
            keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
            sq = neck_square(k, s, b, keep)
            if sq is None:
                continue
            back = 0
            if len(keep) == 2:
                poses = np.concatenate([np.asarray(k)[keep][..., :2], np.asarray(s)[keep][..., None]], -1)[None]
                back = int(apply_rule(pair_geometry(poses), DEFAULT)[0][0])
            cx, cy, half = sq
            H, W = f.shape[:2]
            x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            fn = f"{t:08.2f}.jpg"
            cv2.imwrite(str(out / fn), cv2.resize(f[y0:y1, x0:x1], (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 90])
            idx.append((fn, f"{t:.2f}", back, len(keep)))
        cap.release()
        with open(out / "index.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "t", "back", "n_fighters"])
            w.writerows(idx)
        print(f"{name}: {len(idx)} crops, {sum(i[2] for i in idx)} back-flagged", flush=True)


if __name__ == "__main__":
    main()
