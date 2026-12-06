r"""Read-only check of the detector score on the cached features. Prints only; writes nothing.

    %USERPROFILE%\.venvs\rncv\Scripts\python.exe -B -I learning/scripts/check_detector.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/attempt_clf"), str(ROOT / "research/model")]
import detector_v2 as d2  # noqa: E402

X, y, fight, clip, t = d2.load("_crop")
F = np.unique(fight)
idx = {f: np.where(fight == f)[0] for f in F}
print(f"{len(y)} frames, {len(F)} fights, {100 * y.mean():.1f}% inside attempts")
for name, Xv in (("one frame", X), ("with context", d2.context(X, clip))):
    p = d2.oof(Xv, y, fight)
    rng, boot = np.random.default_rng(0), []
    for _ in range(1000):                      # resample whole fights
        i = np.concatenate([idx[f] for f in rng.choice(F, len(F))])
        boot.append(roc_auc_score(y[i], p[i]))
    per, num, den = [], 0, 0
    for f in F:
        yy = y[idx[f]]
        n = yy.sum() * (len(yy) - yy.sum())    # attempt/non-attempt pairs inside this fight
        if n:
            per.append(roc_auc_score(yy, p[idx[f]]))
            num, den = num + n * per[-1], den + n
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name}: pooled {roc_auc_score(y, p):.3f} (95% {lo:.3f} to {hi:.3f}); within-fight pairs {num / den:.3f}; "
          f"median fight {np.median(per):.2f}; fights below 0.5: {sum(a < .5 for a in per)}/{len(per)}")
