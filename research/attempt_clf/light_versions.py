"""Choke-on light: helpers for versions other than the 2026-12-08 freeze (issue #22 steps 2-3, follow-ups).

Imports the frozen recipe from choke_light_freeze.py (never edits or re-runs its `fit`, which would overwrite the
freeze note and frozen_model.npz). Same recipe: CLIP ViT-B-16 neck crop, normal + mirrored, LR C=0.1 balanced on
standardized features, score = mean of normal and mirrored, 1-s grid, trailing 3-s mean, two cutoffs.

Used by
  light_demo_fight.py   (job A) a leave-this-fight-out light for the demo fight
  light_in_odds.py      (job B) out-of-fold light values for the finish model
  retrain_2026_12_09.py (job C) the dated retrain with the new-fight attempts
Features: cached ones (data/attempt_clf/choke_light/feats_b16*.npy, owned by the CLIP chat, read only) plus, for
clips that had none, the dated extra files: feats_b16_extra_2026-12-09.npz (written by retrain_2026_12_09.py) and
feats_b16_extra_2026-12-09b.npz (the 13 clips first labeled 2026-12-09, made by the #26 prep on 2026-12-10).
"""
import collections
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/attempt_clf"), str(ROOT / "src"), str(ROOT / "tools")]
import choke_light_freeze as clf  # noqa: E402

SP = clf.SP
EXTRA = SP / "feats_b16_extra_2026-12-09.npz"          # retrain_2026_12_09.py writes this one
EXTRAS = [EXTRA, SP / "feats_b16_extra_2026-12-09b.npz"]  # read in this order; a path already present keeps its row


def feature_table(extra=True):
    """path string -> row in (X, Xf). Cached features first, then each dated extra file that exists."""
    z = np.load(SP / "feats_light.npz", allow_pickle=True)
    order = {str(p): k for k, p in enumerate(z["p"])}
    X, Xf = np.load(SP / "feats_b16.npy"), np.load(SP / "feats_b16_flip.npy")
    for path in (EXTRAS if extra else []):
        if not path.exists():
            continue
        with np.load(path, allow_pickle=True) as e:
            n0 = len(X)
            for j, p in enumerate(e["p"]):
                order.setdefault(str(p), n0 + j)
            X, Xf = np.vstack([X, e["X"]]), np.vstack([Xf, e["Xf"]])
    return order, X, Xf


def frames(fight_ok, extra=True):
    """Training frames of the frozen recipe (choke_light_freeze.fit), for the fights where fight_ok(fight_id).
    Positives: cached neck crops inside a labeled RNC span. Negatives: crops 2 s before a span (not inside any labeled
    row) and the no-choke crops in data/crops_neg. Returns a dict of arrays."""
    rows = clf.label_rows()
    rnc = collections.defaultdict(list)
    for r in rows:
        if r["sub_type"] == "rnc":
            rnc[r["video_url"]].append(r)
    spans_all = collections.defaultdict(list)
    for r in rows:
        spans_all[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))
    order, XA, XfA = feature_table(extra)
    F = []
    for clip, rs in sorted(rnc.items()):
        if not fight_ok(rs[0]["fight_id"]):
            continue
        sp = [(float(r["video_time_start"]), float(r["video_time_end"])) for r in rs]
        d = ROOT / "data/crops" / clip
        if (d / "index.csv").exists():
            for i in csv.DictReader(open(d / "index.csv")):
                t, p = float(i["t"]), str(d / i["file"])
                if p not in order:
                    continue
                if any(a <= t <= b for a, b in sp):
                    F.append((clip, t, p, 1, rs[0]["fight_id"]))
                elif any(a - 2 <= t < a for a, b in sp) and not any(a <= t <= b for a, b in spans_all[clip]):
                    F.append((clip, t, p, 0, rs[0]["fight_id"]))
        dn = ROOT / "data/crops_neg" / clip
        if (dn / "index.csv").exists():
            for i in csv.DictReader(open(dn / "index.csv")):
                p = str(dn / i["file"])
                if p in order:
                    F.append((clip, float(i["t"]), p, 0, rs[0]["fight_id"]))
    ix = np.array([order[f[2]] for f in F], dtype=int)
    return {"X": XA[ix], "Xf": XfA[ix], "y": np.array([f[3] for f in F]), "fight": np.array([f[4] for f in F]),
            "clip": np.array([f[0] for f in F]), "t": np.array([f[1] for f in F]), "path": np.array([f[2] for f in F]),
            "rows": rows, "rnc": rnc, "spans_all": spans_all}


def train(D, m):
    from sklearn.linear_model import LogisticRegression
    A = np.vstack([D["X"][m], D["Xf"][m]]); b = np.concatenate([D["y"][m], D["y"][m]])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    c = LogisticRegression(C=clf.C, class_weight="balanced", max_iter=3000).fit((A - mu) / sd, b)
    return mu, sd, c.coef_[0], float(c.intercept_[0])


def score(P, X, Xf):
    mu, sd, w, b0 = P
    return (((X - mu) / sd) @ w + b0 + ((Xf - mu) / sd) @ w + b0) / 2


def oof(D, log=None):
    """Leave-one-fight-out scores for every frame."""
    S = np.zeros(len(D["y"]))
    fights = sorted(set(D["fight"]))
    for k, g in enumerate(fights):
        te = D["fight"] == g
        S[te] = score(train(D, ~te), D["X"][te], D["Xf"][te])
        if log:
            log(f"  fold {k + 1}/{len(fights)}")
    return S


def timelines(D, S):
    """clip -> (grid t, smoothed score with NaN where filled, filled mask), over the clip's cached crop times."""
    TL = {}
    for c in sorted(set(D["clip"])):
        m = D["clip"] == c
        TL[c] = clf.timeline(D["t"][m], S[m], D["t"][m].min(), D["t"][m].max())
    return TL


def cutoffs(D, TL, fp_target=clf.FP_TARGET):
    """Same rule as the freeze: off = 10th pct of training choke seconds, fill = 1st pct of no-choke seconds,
    on = lowest of the 30th-90th pcts with training false positives <= fp_target/min (newfight_test.light_metrics)."""
    import newfight_test as nt
    pos_s, neg_s = [], []
    for c, (g, sm, filled) in TL.items():
        near = np.zeros(len(g), bool); inside = np.zeros(len(g), bool)
        for a, b in D["spans_all"][c]:
            near |= (g >= a - nt.NOCHOKE_BUF) & (g <= b + nt.NOCHOKE_BUF)
        for r in D["rnc"][c]:
            inside |= (g >= float(r["video_time_start"])) & (g <= float(r["video_time_end"]))
        pos_s.append(sm[inside & ~filled]); neg_s.append(sm[~near & ~filled])
    P, N = np.concatenate(pos_s), np.concatenate(neg_s)
    off, fill = float(np.percentile(P, clf.OFF_PCT)), float(np.percentile(N, clf.FILL_PCT))
    by = {c: [r for r in D["rows"] if r["video_url"] == c] for c in TL}
    sweep, chosen = [], None
    for p in clf.PCTS:
        on = float(np.percentile(P, p))
        tl = {c: (g, np.where(fl, fill, sm), clf.lit_from(sm, fl, on, min(off, on))) for c, (g, sm, fl) in TL.items()}
        m = nt.light_metrics(tl, by)
        sweep.append({"on_pct": p, "cutoff_on": on, **{k: float(v) for k, v in m.items() if k != "pass"}})
        if chosen is None and m["fp_per_min"] <= fp_target:
            chosen = sweep[-1]
    chosen = chosen or sweep[-1]
    return {"cutoff_on": chosen["cutoff_on"], "cutoff_off": min(off, chosen["cutoff_on"]), "on_percentile": chosen["on_pct"],
            "fill_score": fill, "out_of_fold": chosen, "sweep": sweep}
