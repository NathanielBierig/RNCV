"""Detector with different ways of fitting the fighter crop into CLIP's square (issue #15, step 2).

CLIP keeps only the middle square of each fighter crop (see REPORT.md next to this script). Variants tried:
- current: the cached features the published detector uses (middle square; data/attempt_clf/feats_crop.npz)
- pad:     the whole crop, padded to a square with CLIP's mean colour (nothing cut; fighters smaller)
- wide:    a square around the crop, filled with real frame pixels as far as the frame allows, the rest padded
           (nothing cut; more surroundings instead of grey bars)
- head:    a square the size of the current one, slid along the crop to centre on the fighters' heads
           (pose head points of the pile); same scale as current, better placed. No head points -> middle.
Same frames, same fighter crop (attempt_clf.pair_crop, unchanged), same CLIP model, same detector (+context,
logistic regression C 0.5, leave-one-fight-out, as detector_v2.py). Only the 42 fights whose video is still in
data/clips/ can be re-extracted, so "current" is re-scored on the same fights and frames.

    python -I archive/research/crop_square/crop_variants.py extract [clip ...]   # resumable, per clip
    python -I archive/research/crop_square/crop_variants.py score   # writes VARIANTS.md next to this script

Features are cached in data/crop_variants/<clip>.npz (git-ignored). The arm reader is not touched.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # archived in archive/research/crop_square/
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
sys.path.insert(0, str(ROOT / "research/model"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt_clf as ac  # noqa: E402
import crop_loss_check as cl  # noqa: E402

OUT = ROOT / "data/crop_variants"
REPORT = Path(__file__).resolve().parent / "VARIANTS.md"
VARIANTS = ["pad", "wide", "head"]
FILL = (104, 116, 122)            # CLIP's mean colour, BGR
N_BOOT, SEED = 2000, 0


def square_pad(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), FILL, np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def square_wide(frame, ox, oy, w, h):
    """Square of side max(w, h) centred on the crop, taken from the frame where it exists, padded elsewhere."""
    s = max(w, h)
    cx, cy = ox + w / 2, oy + h / 2
    H, W = frame.shape[:2]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x0 = min(max(x0, 0), max(W - s, 0)) if s <= W else x0     # shift inside the frame when it fits
    y0 = min(max(y0, 0), max(H - s, 0)) if s <= H else y0
    out = np.full((s, s, 3), FILL, np.uint8)
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    out[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = frame[fy0:fy1, fx0:fx1]
    return out


def square_head(crop, kps, sc, people, ox, oy):
    """Square of side min(w, h) inside the crop, centred on the pile's confident head points along the long axis."""
    h, w = crop.shape[:2]
    s = min(h, w)
    pts = []
    for p in people:
        ok = sc[p, cl.HEAD] >= cl.KP_CONF
        pts += list(kps[p, cl.HEAD][ok] - [ox, oy])
    pts = [q for q in pts if 0 <= q[0] < w and 0 <= q[1] < h]
    if w >= h:
        c = np.mean([q[0] for q in pts]) if pts else w / 2
        x0 = int(round(min(max(c - s / 2, 0), w - s)))
        return crop[:, x0:x0 + s], bool(pts)
    c = np.mean([q[1] for q in pts]) if pts else h / 2
    y0 = int(round(min(max(c - s / 2, 0), h - s)))
    return crop[y0:y0 + s], bool(pts)


def extract(only):
    import open_clip
    import torch
    from PIL import Image
    from yolo_pose_onnx import YoloPoseOnnx
    model, _, prep = open_clip.create_model_and_transforms(ac.ARCH, pretrained=ac.WEIGHTS)
    model.eval()
    det = cl.Recorder(YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx"))
    d = np.load(ROOT / "data/attempt_clf/feats_crop.npz")
    names = list(d["names"])
    clips = ac.clips_and_windows()
    OUT.mkdir(parents=True, exist_ok=True)

    def enc(imgs):
        with torch.no_grad():
            x = torch.stack([prep(Image.fromarray(cv2.cvtColor(g, cv2.COLOR_BGR2RGB))) for g in imgs])
            e = model.encode_image(x).float()
            return (e / e.norm(dim=-1, keepdim=True)).numpy()

    todo = [n for n in sorted(clips) if n in names and ac.clip_path(n).exists()
            and (not only or n in only) and not (OUT / f"{n}.npz").exists()]
    for name in todo:
        t0 = time.time()
        m = d["clip"] == names.index(name)
        want = {round(float(t), 3) for t in d["t"][m]}
        feats = {v: [] for v in VARIANTS + ["current"]}
        ts, has_head, batch = [], [], {v: [] for v in VARIANTS + ["current"]}

        def flush():
            for v in batch:
                if batch[v]:
                    feats[v].append(enc(batch[v])); batch[v] = []

        cap = cv2.VideoCapture(str(ac.clip_path(name)))
        step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / ac.SAMPLE_FPS)))
        i = 0
        for lo, hi in ac.spans_to_extract(clips[name]):         # same frame walk as attempt_clf._extract_new
            if lo > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > hi:
                    break
                if i % step == 0 and t >= lo and round(t, 3) in want:
                    want.discard(round(t, 3))
                    _, f = cap.retrieve()
                    g = ac.pair_crop(det, f)
                    oy, ox = cl.crop_origin(f, g)
                    h, w = g.shape[:2]
                    hd, found = square_head(g, det.kps, det.sc, cl.pile(det.last_boxes), ox, oy)
                    batch["current"].append(g)
                    batch["pad"].append(square_pad(g))
                    batch["wide"].append(square_wide(f, ox, oy, w, h))
                    batch["head"].append(hd)
                    ts.append(round(t, 3)); has_head.append(found)
                    if len(batch["current"]) == 32:
                        flush()
                i += 1
        flush()
        cap.release()
        np.savez_compressed(OUT / f"{name}.npz", t=np.array(ts), has_head=np.array(has_head),
                            **{v: np.concatenate(feats[v]) for v in feats if feats[v]})
        print(f"{name}: {len(ts)} frames, {len(want)} not matched, {time.time() - t0:.0f} s", flush=True)


def paired_bootstrap(ps, y, fight):
    """Fight bootstrap with the same draws for every variant: AUC range per variant and range of the difference
    from 'current'."""
    from sklearn.metrics import roc_auc_score
    fights = np.unique(fight)
    idx = {f: np.where(fight == f)[0] for f in fights}
    rng = np.random.default_rng(SEED)
    aucs = {k: [] for k in ps}
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[f] for f in rng.choice(fights, len(fights))])
        if 0 < y[rows].sum() < len(rows):
            for k in ps:
                aucs[k].append(roc_auc_score(y[rows], ps[k][rows]))
    return {k: np.array(v) for k, v in aucs.items()}


def score():
    import detector_v2 as d2
    from sklearn.metrics import average_precision_score, roc_auc_score
    X, y, fight, clip, t = d2.load_features("_crop")
    names = np.load(ROOT / "data/attempt_clf/feats_crop.npz")["names"]
    keep = np.zeros(len(y), bool)
    Xv = {v: np.zeros((len(y), X.shape[1]), np.float32) for v in VARIANTS + ["current_re"]}
    agree = []
    for ci, n in enumerate(names):
        f = OUT / f"{n}.npz"
        if not f.exists():
            continue
        c = np.load(f)
        pos = {tt: j for j, tt in enumerate(c["t"])}
        for r in np.where(clip == ci)[0]:
            j = pos.get(round(float(t[r]), 3))
            if j is not None:
                keep[r] = True
                for v in VARIANTS:
                    Xv[v][r] = c[v][j]
                Xv["current_re"][r] = c["current"][j]
                agree.append(float(X[r] @ c["current"][j]))
    y, fight, clip = y[keep], fight[keep], clip[keep]
    sets = {"current (cached, middle square)": X[keep]}
    sets.update({f"{v}": Xv[v][keep] for v in VARIANTS})
    sets["current + head (side by side)"] = np.hstack([X[keep], Xv["head"][keep]])
    ps = {k: d2.leave_one_fight_out_scores(d2.add_context(v, clip), y, fight) for k, v in sets.items()}
    ok = np.all([~np.isnan(p) for p in ps.values()], axis=0)
    ps = {k: p[ok] for k, p in ps.items()}
    y, fight = y[ok], fight[ok]
    boot = paired_bootstrap(ps, y, fight)
    base = list(ps)[0]
    agree = np.array(agree)
    lines = ["# Detector: crop-to-square variants (issue #15, step 2)", "",
             f"Generated by `research/attempt_clf/crop_variants.py score`. {len(np.unique(fight))} fights (those whose video "
             f"is still on disk), {len(y):,} frames (base rate {y.mean():.3f}). Same detector as published (+context, "
             f"logistic regression C 0.5, leave-one-fight-out). 95% ranges: {N_BOOT} draws of whole fights (seed {SEED}), "
             "the same draws for every variant, so the differences are paired.", "",
             f"Check: the re-extracted middle-square features match the cached ones (median cosine {np.median(agree):.4f}, "
             f"lowest 1% {np.percentile(agree, 1):.4f}).", "",
             "| Variant | Frame ROC-AUC | 95% range | PR-AUC | Difference vs current | 95% range of difference |",
             "|---|---|---|---|---|---|"]
    for k, p in ps.items():
        a, b = boot[k], boot[k] - boot[base]
        diff = "" if k == base else f"{roc_auc_score(y, p) - roc_auc_score(y, ps[base]):+.3f} | {np.percentile(b, 2.5):+.3f} to {np.percentile(b, 97.5):+.3f}"
        lines.append(f"| {k} | {roc_auc_score(y, p):.3f} | {np.percentile(a, 2.5):.3f} to {np.percentile(a, 97.5):.3f} | "
                     f"{average_precision_score(y, p):.3f} | {diff or '- | -'} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["extract"]:
        extract(set(sys.argv[2:]))
    elif sys.argv[1:2] == ["score"]:
        score()
    else:
        print(__doc__)
