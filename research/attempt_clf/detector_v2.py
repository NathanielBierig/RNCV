"""Attempt detector v2 experiments on the cached CLIP features (no new extraction, CPU, ~1 min).

    python -I research/attempt_clf/detector_v2.py

Same leave-one-fight-out protocol as attempt_clf.py / detector_events.py. Variants:
- frame: one frame's embedding (the v1 detector)
- +context: also the mean embedding over the past ~2 s and ~4 s, and the change vs the past 3 s
  ("the arm comes across" rather than "two men on the ground")
- full+crop: whole-frame and fighter-crop embeddings side by side
Each variant reports pooled ROC-AUC / PR-AUC (raw and ~2 s smoothed) and the event metrics of
detector_events.py at its best threshold. Every variant is listed, so the pick isn't hidden selection,
but with 19 fights the differences between close variants are noise-sized.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
sys.path.insert(0, str(ROOT / "research/model"))
import attempt_clf as ac  # noqa: E402
import detector_events as de  # noqa: E402

FPS = ac.SAMPLE_FPS


def load_features(tag):
    """Load a saved feature table: (features, inside-attempt labels, fight ids, clip ids, times in seconds)."""
    cached = np.load(ROOT / f"data/attempt_clf/feats{tag}.npz")
    return cached["X"], cached["y"], cached["fight"], cached["clip"], cached["t"]


def past_mean(X, clip, k):
    """Mean of the previous k frames (causal: usable live), per clip."""
    out = np.zeros_like(X)
    for c in np.unique(clip):
        idx = np.where(clip == c)[0]
        running_sum = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X[idx]]), 0)
        for j in range(len(idx)):
            lo = max(0, j - k)
            out[idx[j]] = (running_sum[j + 1] - running_sum[lo]) / (j + 1 - lo)
    return out


def add_context(X, clip):
    """Add the recent past to each frame: means over the last ~2 s and ~4 s, and the change vs the last ~3 s."""
    mean_2s, mean_4s, mean_3s = (past_mean(X, clip, int(2 * FPS)), past_mean(X, clip, int(4 * FPS)),
                                 past_mean(X, clip, int(3 * FPS)))
    return np.hstack([X, mean_2s, mean_4s, X - mean_3s])


def leave_one_fight_out_scores(X, y, fight, C=0.5, pca=None):
    """Score every frame with a logistic regression trained on all the other fights (NaN where untrainable)."""
    scores = np.full(len(y), np.nan)
    for f in np.unique(fight):
        held_out = fight == f
        if y[~held_out].min() == y[~held_out].max():
            continue
        train_feats, test_feats = X[~held_out], X[held_out]
        if pca:
            pca_model = PCA(pca, random_state=0).fit(train_feats)
            train_feats, test_feats = pca_model.transform(train_feats), pca_model.transform(test_feats)
        model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(train_feats, y[~held_out])
        scores[held_out] = model.predict_proba(test_feats)[:, 1]
    return scores


def aligned_clips(tag="_crop"):
    """(name, windows) in the clip-index order stored with the features (labels can change after extraction)."""
    names = np.load(ROOT / f"data/attempt_clf/feats{tag}.npz")["names"]
    windows_by_clip = dict(ac.clips_and_windows())
    return [(n, windows_by_clip.get(n, {"win": []})) for n in names]


def best_event_scores(p, y, clip, t, clips):
    """Turn frame scores into detection windows and return, at the best threshold,
    (share of attempts with a good window, share overlapped, false alarms per minute, threshold)."""
    smoothed = ac.smooth_per_clip(np.nan_to_num(p), clip, int(round(2 * FPS)) | 1)
    negative_minutes = (y == 0).sum() / FPS / 60
    best = None
    for threshold in np.arange(0.3, 0.86, 0.05):
        n_attempts = good = overlapped = false_alarms = 0
        for clip_index, (name, info) in enumerate(clips):
            in_clip = clip == clip_index
            if not in_clip.any():
                continue
            detected = de.windows(t[in_clip], smoothed[in_clip], threshold, threshold - 0.15)
            for start, end in info["win"]:
                n_attempts += 1
                overlapping = [w for w in detected if w[0] <= end and w[1] >= start]
                if overlapping:
                    overlapped += 1
                    closest = min(overlapping, key=lambda w: abs(w[0] - start))
                    overlap_ratio = ((min(end, closest[1]) - max(start, closest[0]))
                                     / (max(end, closest[1]) - min(start, closest[0])))
                    good += abs(closest[0] - start) <= 2.0 and overlap_ratio >= 0.3
            false_alarms += sum(1 for w in detected if not any(w[0] <= end and w[1] >= start for start, end in info["win"]))
        result = (good / n_attempts, overlapped / n_attempts, false_alarms / negative_minutes, threshold)
        best = result if best is None or result[0] > best[0] else best
    return best


def main():
    """Score every detector variant and print one table row each."""
    clips = aligned_clips()
    crop_feats, y, fight, clip, t = load_features("_crop")       # the crop cache is the one kept current (features per clip)
    variants = {
        "frame, crop (v1)": (crop_feats, {}),
        "+context, crop (v2)": (add_context(crop_feats, clip), {}),
        "+context, crop, PCA 64": (add_context(crop_feats, clip), {"pca": 64}),
        "+context, crop, C 0.05": (add_context(crop_feats, clip), {"C": 0.05}),
        "+context, crop, C 2": (add_context(crop_feats, clip), {"C": 2.0}),
    }
    older_feats = {}
    for tag in ("", "_crop_b16"):                # older whole-frame / bigger-backbone caches, only if still aligned
        try:
            feats = load_features(tag)[0]
            if len(feats) == len(y):
                older_feats[tag] = feats
        except FileNotFoundError:
            pass
    if "" in older_feats:
        variants["+context, full+crop"] = (add_context(np.hstack([older_feats[""], crop_feats]), clip), {})
    print(f"{len(np.unique(fight))} fights, {len(y)} frames, base rate {y.mean():.2f}\n")
    print(f"{'variant':34s} {'ROC':>5s} {'ROC sm':>6s} {'PR':>5s} {'PR sm':>6s} | {'good win':>8s} {'overlap':>7s} {'FA/min':>6s} {'th':>4s}")
    for name, (X, options) in variants.items():
        scores = leave_one_fight_out_scores(X, y, fight, **options)
        scored = ~np.isnan(scores)
        smoothed = ac.smooth_per_clip(np.nan_to_num(scores), clip, 5)
        good, overlapped, fa_per_min, threshold = best_event_scores(scores, y, clip, t, clips)
        print(f"{name:34s} {roc_auc_score(y[scored], scores[scored]):5.2f} {roc_auc_score(y[scored], smoothed[scored]):6.2f} "
              f"{average_precision_score(y[scored], scores[scored]):5.2f} {average_precision_score(y[scored], smoothed[scored]):6.2f} | "
              f"{good:8.2f} {overlapped:7.2f} {fa_per_min:6.2f} {threshold:4.2f}", flush=True)


if __name__ == "__main__":
    main()
