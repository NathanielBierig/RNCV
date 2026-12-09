"""Back-control flag for every saved attempt crop (data/crops/<clip>/index.csv), for the "choke on" light re-test
(reports/clip_choke_start.md, Part 3). Re-runs the fine-tuned pose model at each crop's time, drops the referee,
keeps the two overlapping fighters (same as tools/save_neck_crops.py) and applies src/back_rule.py (default thresholds).

    python -I research/attempt_clf/flag_back_attempts.py

Output: data/crops_back/<clip>.csv (file, t, back, n_fighters). Reads local video; writes only flags. LOCAL ONLY.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
REF_THR = 0.6


def main():
    import attempt_clf as ac
    from back_rule import DEFAULT, apply_rule, pair_geometry
    from referee import referee_score
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    outdir = ROOT / "data/crops_back"
    outdir.mkdir(parents=True, exist_ok=True)
    for d in sorted((ROOT / "data/crops").iterdir()):
        out = outdir / f"{d.name}.csv"
        path = ac.clip_path(d.name)
        if out.exists() or not (d / "index.csv").exists() or not path.exists():
            continue
        idx = list(csv.DictReader(open(d / "index.csv")))
        want = sorted(float(i["t"]) for i in idx)
        by_t = {float(i["t"]): i["file"] for i in idx}
        cap = cv2.VideoCapture(str(path))
        res, k_i = [], 0
        while k_i < len(want):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, want[k_i] - 3.0) * 1000)
            while k_i < len(want):
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok:
                    k_i = len(want)
                    break
                if t < want[k_i] - 0.02:
                    if want[k_i] - t > 6:      # big gap: seek instead of grabbing through
                        break
                    continue
                if abs(t - want[k_i]) > 0.02:  # passed it without an exact match: skip this one
                    k_i += 1
                    continue
                _, f = cap.retrieve()
                k, s = det(f, nms_thr=0.65, score_thr=0.25)
                b = det.last_boxes
                fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= REF_THR]
                back, n = 0, 0
                if fighters:
                    top = b[fighters[0]]
                    keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
                    n = len(keep)
                    if n == 2:
                        poses = np.concatenate([np.asarray(k)[keep][..., :2], np.asarray(s)[keep][..., None]], -1)[None]
                        back = int(apply_rule(pair_geometry(poses), DEFAULT)[0][0])
                res.append((by_t[want[k_i]], f"{want[k_i]:.2f}", back, n))
                k_i += 1
        cap.release()
        with open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "t", "back", "n_fighters"])
            w.writerows(res)
        print(f"{d.name}: {len(res)}/{len(want)} flagged, {sum(r[2] for r in res)} back", flush=True)


if __name__ == "__main__":
    main()
