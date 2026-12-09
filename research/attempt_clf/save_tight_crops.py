"""Tighter neck/arm crops for the "choke on" light (reports/choke_light_tightcrop.md). No pose model: reads the saved
skeletons data/attempt_clf/choke_light/pose/<clip>.npz, seeks each crop time in the clip and cuts two crop variants.

    python -I research/attempt_clf/save_tight_crops.py [--wait]     # --wait: keep polling until all pose files exist

Output: data/crops_tight/<A|B>/<clip>/<seconds>.jpg + index.csv (file, t, kind pos/neg, fallback). LOCAL ONLY (UFC pixels).
A = box over both heads+shoulders+elbows/wrists near the neck; B = old centre, 0.6 x old half-size.
Finished clips (index.csv present in both variants) are skipped on restart.
Items with found=False (pose not run at that time; the pose pass was reduced to ~1/s attempt and ~1 per 2 s no-choke
on the owner's order) are skipped: no crop, no index row. fallback=1 only when found but no head point / box too small.
"""
import csv, re, shutil, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
POSE = ROOT / "data/attempt_clf/choke_light/pose"
OUT = ROOT / "data/crops_tight"
SIZE, CONF = 224, 0.3
def new_test_clips():
    """clips reserved for the clean new-fight test (phase3_labels/NEW_TEST_FIGHTS.md): never cut or scored here"""
    txt = open(ROOT / "phase3_labels/NEW_TEST_FIGHTS.md", encoding="utf-8").read()
    return set(re.findall(r"`([^`]+\.(?:mp4|webm))`", txt))

HEAD, SHOULD, ARMS = [0, 1, 2, 3, 4], [5, 6], [7, 8, 9, 10]


def crops_for(kp, box):
    """kp [2,17,3], box [2,4] (NaN for missing fighter) -> {'A': (cx,cy,half), 'B': (cx,cy,half)} or None"""
    fi = [j for j in range(2) if not np.isnan(kp[j]).all()]
    heads = np.array([kp[j][h, :2] for j in fi for h in HEAD if kp[j][h, 2] > CONF])
    if len(heads) == 0:
        return None
    cx, cy = heads.mean(0)
    pile_h = np.nanmax(box[fi, 3]) - np.nanmin(box[fi, 1])
    spread = np.ptp(heads, axis=0).max() if len(heads) > 1 else 0.0
    old_half = max(48.0, 0.35 * pile_h, 0.8 * spread)
    B = (cx, cy, max(32.0, 0.6 * old_half))
    u = max(spread, 40.0)
    pts = list(heads) + [kp[j][h, :2] for j in fi for h in SHOULD if kp[j][h, 2] > CONF]
    for j in fi:
        for h in ARMS:
            if kp[j][h, 2] > CONF and np.hypot(*(kp[j][h, :2] - (cx, cy))) <= 2.0 * u:
                pts.append(kp[j][h, :2])
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    A = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(32.0, 0.6 * (hi - lo).max()))
    return {"A": A, "B": B}


def cut(f, sq):
    cx, cy, half = sq
    H, W = f.shape[:2]
    x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return cv2.resize(f[y0:y1, x0:x1], (SIZE, SIZE))


def done(name):
    return all((OUT / v / name / "index.csv").exists() for v in "AB")


def process(name):
    import attempt_clf as ac
    z = np.load(POSE / f"{name}.npz", allow_pickle=True)
    path = ac.clip_path(name)
    n = len(z["t"])
    for v in "AB":
        (OUT / v / name).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    rows = {"A": [], "B": []}
    nfb, last, cur = 0, None, None
    for i in range(n):
        want, src, fn = float(z["t"][i]), str(z["src"][i]), str(z["fname"][i])
        if not z["found"][i]:      # no keypoints run for this time (reduced pose pass): skip, never mix in old crops
            continue
        old = ROOT / ("data/crops" if src == "pos" else "data/crops_neg") / name / fn
        sq = crops_for(z["kps"][i], z["boxes"][i]) if z["found"][i] else None
        res = {"A": None, "B": None}
        if sq is not None:
            f = None
            if last is not None and abs(last[0] - want) <= 0.02:
                f = last[1]
            else:
                if cur is None or want < cur - 0.02 or want - cur > 6:   # read forward when close, seek otherwise
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, want - 3.0) * 1000)
                while True:
                    ok = cap.grab()
                    if not ok:
                        cur = None
                        break
                    cur = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if cur < want - 0.02:
                        continue
                    if abs(cur - want) <= 0.02:
                        _, f = cap.retrieve()
                        last = (want, f)
                    break
            if f is not None:
                res = {v: cut(f, sq[v]) for v in "AB"}
        fb = int(res["A"] is None or res["B"] is None)
        nfb += fb
        for v in "AB":
            dst = OUT / v / name / fn
            if fb:
                shutil.copyfile(old, dst)
            else:
                cv2.imwrite(str(dst), res[v], [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows[v].append((fn, f"{want:.2f}", src, fb))
    cap.release()
    for v in "AB":
        with open(OUT / v / name / "index.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "t", "kind", "fallback"]); w.writerows(rows[v])
    print(f"{name}: {n} crops, {nfb} fallback", flush=True)


def main():
    import attempt_clf as ac
    wait = "--wait" in sys.argv
    names = sorted({d.name for b in ("data/crops", "data/crops_neg") for d in (ROOT / b).iterdir() if (d / "index.csv").exists()} - new_test_clips())
    while True:
        todo = [c for c in names if not done(c) and ac.clip_path(c).exists()]
        ready = [c for c in todo if (POSE / f"{c}.npz").exists()]
        for c in ready:
            process(c)
        missing = [c for c in todo if c not in ready]
        if not wait or not missing:
            break
        print(f"waiting for pose files: {len(missing)} clips left", flush=True)
        time.sleep(120)


if __name__ == "__main__":
    main()
