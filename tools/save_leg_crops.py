"""Save hips-and-legs crops for every labeled attempt (speculative leg-control test, GitHub issue 17).

    python -I tools/save_leg_crops.py           # all labeled clips still on disk that have no leg crops yet

Same approach as tools/save_neck_crops.py (4 frames per second from attempt start - 2 s to end + 1 s, fine-tuned pose
model, referee dropped, up to two overlapping fighters), but the square is placed on the fighters' confident hip, knee
and ankle points (COCO 11-16): leg control is at the waist and the feet. Fallback, fixed before any score was seen:
with fewer than 3 confident leg points, the square covers the lower 60% of the fighters' box.
Saved as 224x224 JPEGs in data/crops_legs/<clip>/ with index.csv (file, t, row_key, how). UFC pixels: LOCAL ONLY
(data/ is git-ignored), never uploaded.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
FPS_OUT, PRE, POST, SIZE, REF_THR = 4.0, 2.0, 1.0, 224, 0.6
LEGS = [11, 12, 13, 14, 15, 16]
OUT = ROOT / "data/crops_legs"


def leg_square(k, s, b, keep):
    pts = np.array([k[j][h] for j in keep for h in LEGS if s[j][h] > 0.3]).reshape(-1, 2)
    x0, y0, x1, y1 = b[keep, 0].min(), b[keep, 1].min(), b[keep, 2].max(), b[keep, 3].max()
    if len(pts) >= 3:
        cx, cy = pts.mean(0)
        half = max(48.0, 0.35 * (y1 - y0), 0.65 * np.ptp(pts, axis=0).max())
        return cx, cy, half, "legs"
    ly0 = y0 + 0.4 * (y1 - y0)
    return (x0 + x1) / 2, (ly0 + y1) / 2, max(48.0, (x1 - x0) / 2, (y1 - ly0) / 2), "box"


def main():
    import attempt_clf as ac
    from referee import referee_score
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    rows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["video_url"], []).append(r)
    for name, rs in sorted(by.items()):
        path = ac.clip_path(name)
        out = OUT / name
        if not path.exists() or (out / "index.csv").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        wins = [(float(r["video_time_start"]) - PRE, float(r["video_time_end"]) + POST,
                 "|".join([r["fight_id"], r["round"], r["video_url"], r["video_time_start"]])) for r in rs]
        cap = cv2.VideoCapture(str(path))
        idx, nxt = [], 0.0
        for w0, w1, _ in sorted(wins):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, w0 - 3.0) * 1000)
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > w1:
                    break
                hit = [w for w in wins if w[0] <= t <= w[1]]
                if not hit or t < nxt:
                    continue
                nxt = t + 1 / FPS_OUT
                _, f = cap.retrieve()
                k, s = det(f, nms_thr=0.65, score_thr=0.25)
                b = det.last_boxes
                fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= REF_THR]
                if not fighters:
                    continue
                top = b[fighters[0]]
                keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
                cx, cy, half, how = leg_square(k, s, b, keep)
                H, W = f.shape[:2]
                x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
                if x1 - x0 < 20 or y1 - y0 < 20:
                    continue
                fn = f"{t:08.2f}.jpg"
                cv2.imwrite(str(out / fn), cv2.resize(f[y0:y1, x0:x1], (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 90])
                idx.append((fn, f"{t:.2f}", hit[0][2], how))
        cap.release()
        with open(out / "index.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "t", "row_key", "how"])
            w.writerows(idx)
        print(f"{name}: {len(idx)} crops ({sum(i[3] == 'box' for i in idx)} fallback)", flush=True)


if __name__ == "__main__":
    main()
