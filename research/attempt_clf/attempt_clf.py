"""No-pose RNC attempt detector: CLIP image features + logistic regression, leave-one-fight-out.

For every clip referenced in phase3_labels/labels.csv (plus fully watched no-RNC rounds), frames are
sampled at SAMPLE_FPS per second. Label = 1 if the frame lies inside a labeled attempt window
[video_time_start, video_time_end], else 0. Each frame -> CLIP ViT-B-32 embedding (laion2b, CPU),
cached in data/attempt_clf/feats.npz. Then: train on all fights but one, test on the held-out fight,
for every fight. Reports frame-level ROC-AUC / PR-AUC per fold and pooled, with and without
temporal smoothing (moving average over ~2 s).

    python -I research/attempt_clf/attempt_clf.py [--crop] [--refresh]
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_FPS = 2.0                     # frames sampled per second of video
CROP = "--crop" in sys.argv          # crop each frame to the fighters (pair box) instead of the whole frame
B16 = "--b16" in sys.argv            # bigger image backbone (ViT-B-16, about 3x slower on CPU)
ARCH, WEIGHTS = ("ViT-B-16", "laion2b_s34b_b88k") if B16 else ("ViT-B-32", "laion2b_s34b_b79k")
TAG = ("_crop" if CROP else "") + ("_b16" if B16 else "")
CACHE = ROOT / f"data/attempt_clf/feats{TAG}.npz"
REPORT = ROOT / f"reports/attempt_clf{TAG}.md"


def pair_crop(detector, frame, pad=0.25):
    """Crop a frame to the two fighters (padded), or return the whole frame if nobody is found.

    The crop is the union of the person boxes that overlap the top-scoring box (the pile). Person boxes are
    reliable even when skeletons are mixed."""
    detector(frame, nms_thr=0.65, score_thr=0.25)
    boxes = detector.last_boxes
    if not len(boxes):
        return frame
    top_box = boxes[0]
    pile = [box for box in boxes if not (box[2] < top_box[0] or box[0] > top_box[2]
                                         or box[3] < top_box[1] or box[1] > top_box[3])]
    x0, y0 = min(box[0] for box in pile), min(box[1] for box in pile)
    x1, y1 = max(box[2] for box in pile), max(box[3] for box in pile)
    pile_w, pile_h = x1 - x0, y1 - y0
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = int(max(0, x0 - pad * pile_w)), int(max(0, y0 - pad * pile_h))
    x1, y1 = int(min(frame_w, x1 + pad * pile_w)), int(min(frame_h, y1 + pad * pile_h))
    return frame[y0:y1, x0:x1] if x1 > x0 + 10 and y1 > y0 + 10 else frame
WATCHED_BEFORE, WATCHED_AFTER = 120.0, 30.0   # seconds kept around the labeled attempts of a clip
# Fully watched rounds with no RNC: all frames are negatives (clip name -> fight id).
NO_RNC_CLIPS = {"f22_pimblett_leavitt_r1.mp4": "8e02bdaac8ed50e5"}


def clip_path(name):
    """Find a video by name in data/clips/ or a subfolder (to_label/, demos/)."""
    hits = list((ROOT / "data/clips").rglob(name))
    return hits[0] if hits else ROOT / "data/clips" / name


def clips_and_windows():
    """Map each usable clip to its fight, its labeled attempt windows and whether it is a compilation."""
    rows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    clips = {}
    for row in rows:
        clip = clips.setdefault(row["video_url"], {"fight": row["fight_id"], "win": [], "compilation": False})
        clip["win"].append((float(row["video_time_start"]), float(row["video_time_end"])))
        clip["compilation"] |= "compilation" in row["notes"]
    for name, fight_id in NO_RNC_CLIPS.items():
        if clip_path(name).exists():
            clips.setdefault(name, {"fight": fight_id, "win": [], "compilation": False})
    clip_cache_dir = CACHE.parent / f"clips{TAG}"         # a clip whose features are cached no longer needs its video
    return {k: v for k, v in clips.items() if clip_path(k).exists() or (clip_cache_dir / f"{k}.npz").exists()}


def build_feature_table(clips):
    """Gather every clip's cached frame features into one table with frame labels, saved as CACHE.

    Features are cached per clip (data/attempt_clf/clips<TAG>/<clip>.npz), so new labels never force a
    re-extraction: only clips without a cache file are processed; frame labels are recomputed from the current labels.csv."""
    clip_cache_dir = CACHE.parent / f"clips{TAG}"
    clip_cache_dir.mkdir(parents=True, exist_ok=True)
    missing = {k: v for k, v in clips.items() if not (clip_cache_dir / f"{k}.npz").exists()}
    if missing:
        extract_clip_features(missing, clip_cache_dir)
    features, inside_attempt, fight_ids, clip_ids, times = [], [], [], [], []
    for clip_index, (name, info) in enumerate(sorted(clips.items())):
        cached = np.load(clip_cache_dir / f"{name}.npz")
        keep = np.ones(len(cached["t"]), bool)
        if info["compilation"]:   # other finishes in a compilation are unlabeled: only frames near labeled attempts
            keep = np.zeros(len(cached["t"]), bool)
            for start, end in info["win"]:
                keep |= (cached["t"] >= start - 20) & (cached["t"] <= end + 10)
        elif info["win"]:    # full-fight videos: only the watched stretch (unwatched rounds may hide unlabeled attempts)
            lo = min(start for start, _ in info["win"]) - WATCHED_BEFORE
            hi = max(end for _, end in info["win"]) + WATCHED_AFTER
            keep = (cached["t"] >= lo) & (cached["t"] <= hi)
        clip_times = cached["t"][keep]
        features.append(cached["X"][keep]); times.append(clip_times)
        inside_attempt.append(np.array([int(any(start <= t <= end for start, end in info["win"])) for t in clip_times]))
        fight_ids += [info["fight"]] * len(clip_times); clip_ids += [clip_index] * len(clip_times)
        print(f"{name}: {len(clip_times)} frames, {inside_attempt[-1].sum()} inside attempts", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X=np.concatenate(features), y=np.concatenate(inside_attempt), fight=np.array(fight_ids),
                        clip=np.array(clip_ids), t=np.concatenate(times), names=np.array(sorted(clips)))


def spans_to_extract(info):
    """List the video seconds worth extracting for one clip, as merged (start, end) spans.

    That is the watched stretch (compilations: around each labeled attempt; a fully watched no-RNC round:
    everything), a little wider than what build_feature_table() keeps."""
    if not info["win"]:
        return [(0.0, 1e9)]
    if info["compilation"]:
        spans = sorted((start - 25, end + 15) for start, end in info["win"])
    else:
        spans = [(min(start for start, _ in info["win"]) - WATCHED_BEFORE - 10,
                  max(end for _, end in info["win"]) + WATCHED_AFTER + 5)]
    merged = []
    for lo, hi in spans:                        # merge overlaps
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((max(0.0, lo), hi))
    return merged


def extract_clip_features(clips, clip_cache_dir):
    """Run CLIP on the sampled frames of each clip (and their mirror images) and save one cache file per clip."""
    import open_clip
    import torch
    from PIL import Image
    model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=WEIGHTS)
    model.eval()
    detector = None
    if CROP:
        sys.path.insert(0, str(ROOT / "src"))
        from yolo_pose_onnx import YoloPoseOnnx
        detector = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")

    def embed_batch(batch, feats, feats_mirrored):
        """Fingerprints of the frames and of their mirror images: a mirrored choke teaches the other side."""
        with torch.no_grad():
            images = torch.stack(batch)
            for out, x in ((feats, images), (feats_mirrored, torch.flip(images, dims=[3]))):
                emb = model.encode_image(x).float()
                out.append((emb / emb.norm(dim=-1, keepdim=True)).numpy())

    for name, info in sorted(clips.items()):
        feats, feats_mirrored, times = [], [], []
        cap = cv2.VideoCapture(str(clip_path(name)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_step = max(1, int(round(fps / SAMPLE_FPS)))
        frame_no, batch, batch_times = 0, [], []
        for lo, hi in spans_to_extract(info):           # only the stretch the detector uses (walkouts, other rounds skipped)
            if lo > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0     # real timestamp: webm clips can drift ~10 s from i/fps
                if not ok or t > hi:
                    break
                if frame_no % frame_step == 0 and t >= lo:
                    _, frame = cap.retrieve()
                    image = pair_crop(detector, frame) if detector is not None else frame
                    batch.append(preprocess(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))))
                    batch_times.append(t)
                frame_no += 1
                if len(batch) == 32:
                    embed_batch(batch, feats, feats_mirrored); times += batch_times; batch, batch_times = [], []
        if batch:
            embed_batch(batch, feats, feats_mirrored); times += batch_times
        cap.release()
        np.savez_compressed(clip_cache_dir / f"{name}.npz", X=np.concatenate(feats), Xm=np.concatenate(feats_mirrored),
                            t=np.array(times))
        print(f"extracted {name}: {len(times)} frames", flush=True)


def smooth_per_clip(scores, clip, width):
    """Moving average of the scores over `width` frames, done separately inside each clip."""
    out = scores.copy()
    for c in np.unique(clip):
        in_clip = clip == c
        out[in_clip] = np.convolve(scores[in_clip], np.ones(width) / width, mode="same")
    return out


def evaluate_leave_one_fight_out():
    """Score every fight with a model trained on the other fights and write the report (REPORT)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    cached = np.load(CACHE)
    features, inside_attempt, fight, clip = cached["X"], cached["y"], cached["fight"], cached["clip"]
    scores = np.full(len(inside_attempt), np.nan)
    lines = [f"# No-pose RNC attempt detector (CLIP {ARCH} + logistic regression)" + (", fighter crop" if CROP else ""), "",
             f"Frames sampled at {SAMPLE_FPS}/s from every labeled clip (+ watched no-RNC rounds). Positive = inside a labeled attempt window. "
             "**Leave-one-fight-out:** each fight is scored by a model that never saw it.", "",
             "| Held-out fight | Frames | % inside attempts | ROC-AUC | PR-AUC (base rate) |", "|---|---|---|---|---|"]
    for f in np.unique(fight):
        held_out = fight == f
        if inside_attempt[~held_out].min() == inside_attempt[~held_out].max():
            continue
        model = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(features[~held_out],
                                                                                     inside_attempt[~held_out])
        scores[held_out] = model.predict_proba(features[held_out])[:, 1]
        truth, held_scores = inside_attempt[held_out], scores[held_out]
        auc = roc_auc_score(truth, held_scores) if 0 < truth.sum() < held_out.sum() else float("nan")
        pr_auc = average_precision_score(truth, held_scores) if truth.sum() else float("nan")
        lines.append(f"| {f[:8]} | {held_out.sum()} | {100 * truth.mean():.0f}% | {auc:.2f} | {pr_auc:.2f} ({truth.mean():.2f}) |")
    scored = ~np.isnan(scores)
    smoothed = smooth_per_clip(np.nan_to_num(scores), clip, 5)
    y_ok = inside_attempt[scored]
    lines += ["", f"**Pooled (all held-out frames):** ROC-AUC **{roc_auc_score(y_ok, scores[scored]):.2f}**, PR-AUC **{average_precision_score(y_ok, scores[scored]):.2f}** "
              f"(base rate {y_ok.mean():.2f}). With ~2 s smoothing: ROC-AUC {roc_auc_score(y_ok, smoothed[scored]):.2f}, PR-AUC {average_precision_score(y_ok, smoothed[scored]):.2f}.",
              "", "ROC-AUC 0.5 = guessing, 1.0 = perfect. PR-AUC is compared to the base rate (a guesser scores the base rate).",
              "Caveat: few fights, and some clips are almost all attempt (few negatives), so per-fight AUCs are noisy or undefined (nan)."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-5:]))


if __name__ == "__main__":
    if not CACHE.exists() or "--refresh" in sys.argv:
        build_feature_table(clips_and_windows())          # only new clips are extracted; labels are re-applied to all
    evaluate_leave_one_fight_out()
