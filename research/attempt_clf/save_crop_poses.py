"""Save pose skeletons at every saved crop time (attempt crops data/crops/*/index.csv and no-choke crops
data/crops_neg/*/index.csv) for the "choke on" light pose cue (reports/choke_light_posecue.md). The pose model runs ONCE
here; other sessions (tighter crops) reuse the saved keypoints.

    python -I research/attempt_clf/save_crop_poses.py [shard_index n_shards]

Output per clip: data/attempt_clf/choke_light/pose/<clip>.npz  (LOCAL ONLY, git-ignored; derived data, no footage)
  fname [n] str (crop file name; key is not 'file', which clashes with numpy's savez argument), t [n], src [n] ('pos' = data/crops, 'neg' = data/crops_neg), found [n] bool (frame matched within 0.02 s),
  n_fighters [n] (0-2 kept, referee dropped, same overlap rule as tools/save_neck_crops.py),
  kps [n,2,17,3] (x, y, score; NaN for a missing fighter), boxes [n,2,4] (NaN if missing), W, H (frame size).
Clips are written one at a time (written atomically); finished clips are skipped on restart. Clips with attempt crops first.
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
THIN = {"pos": 0.9, "neg": 1.9}   # min seconds between posed items per source (clips written before this: every item)
OUT = ROOT / "data/attempt_clf/choke_light/pose"


def main():
    import attempt_clf as ac
    from referee import referee_score
    from yolo_pose_onnx import YoloPoseOnnx
    shard, nsh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    test_n = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # test: first N items of one clip, written to argv[4]
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else OUT
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted({d.name for d in (ROOT / "data/crops").iterdir() if (d / "index.csv").exists()})
    names += sorted({d.name for d in (ROOT / "data/crops_neg").iterdir() if (d / "index.csv").exists()} - set(names))
    for ci, name in enumerate(names):
        if ci % nsh != shard:
            continue
        out = out_dir / f"{name}.npz"
        path = ac.clip_path(name)
        if out.exists() or not path.exists():
            if not path.exists():
                print(f"{name}: clip missing, skipped", flush=True)
            continue
        items = []
        for src, base in (("pos", "data/crops"), ("neg", "data/crops_neg")):
            f = ROOT / base / name / "index.csv"
            if f.exists():
                items += [(float(i["t"]), src, i["file"]) for i in csv.DictReader(open(f))]
        items.sort(key=lambda x: x[0])
        # Cheap-CPU cut (owner, 2026-12-08): pose only on ~1 frame/s of attempt crops and every ~2 s of no-choke
        # crops; the other items stay in the file with found=False (NaN), so file layout and readers are unchanged.
        keep_idx, last_t = set(), {"pos": -1e9, "neg": -1e9}
        for k, (t, src, _) in enumerate(items):
            if t - last_t[src] >= THIN[src]:
                keep_idx.add(k); last_t[src] = t
        if test_n:
            items = items[:test_n]
        n = len(items)
        kps = np.full((n, 2, 17, 3), np.nan, np.float32)
        boxes = np.full((n, 2, 4), np.nan, np.float32)
        nf = np.zeros(n, np.int8)
        found = np.zeros(n, bool)
        cap = cv2.VideoCapture(str(path))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        k_i, last = 0, None   # last = (t, index of the item it was stored in)
        while k_i < n:
            if k_i not in keep_idx:
                k_i += 1
                continue
            want = items[k_i][0]
            if last is not None and abs(last[0] - want) <= 0.02:   # same frame as the previous item
                j = last[1]
                kps[k_i], boxes[k_i], nf[k_i], found[k_i] = kps[j], boxes[j], nf[j], found[j]
                k_i += 1
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, want - 3.0) * 1000)
            while k_i < n:
                if k_i not in keep_idx:
                    k_i += 1
                    continue
                want = items[k_i][0]
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok:
                    k_i = n
                    break
                if last is not None and abs(last[0] - want) <= 0.02:
                    break
                if t < want - 0.02:
                    if want - t > 6:
                        break
                    continue
                if abs(t - want) > 0.02:
                    k_i += 1          # passed without an exact match: stays found=False
                    continue
                _, f = cap.retrieve()
                k, s = det(f, nms_thr=0.65, score_thr=0.25)
                b = det.last_boxes
                fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= REF_THR]
                if fighters:
                    top = b[fighters[0]]
                    keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
                    for slot, j in enumerate(keep):
                        kps[k_i, slot, :, :2] = k[j]
                        kps[k_i, slot, :, 2] = s[j]
                        boxes[k_i, slot] = b[j]
                    nf[k_i] = len(keep)
                found[k_i] = True
                last = (want, k_i)
                k_i += 1
        cap.release()
        tmp = out_dir / f"{name}.tmp.npz"
        np.savez_compressed(tmp, fname=np.array([x[2] for x in items]), t=np.array([x[0] for x in items]),
                            src=np.array([x[1] for x in items]), found=found, n_fighters=nf, kps=kps, boxes=boxes, W=W, H=H)
        tmp.replace(out)
        print(f"{name}: {found.sum()}/{n} frames, 2 fighters in {(nf == 2).sum()}", flush=True)
        if test_n:
            return


if __name__ == "__main__":
    main()
