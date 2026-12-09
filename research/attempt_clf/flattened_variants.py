"""Issue 22 step 0: cheap improvement tries for the opponent-flattened reader, on the FROZEN training fights only.

    python -I research/attempt_clf/flattened_variants.py          -> prints a table (reports/flattened_variants.md by hand)

Uses only saved features (no new model pass): fighter-crop CLIP ViT-B-32 at 2 fps (data/attempt_clf/clips_crop/),
and for one side check the whole-frame features (data/attempt_clf/clips_frame_try/, 42 clips).
Rows are restricted to the fights in flattened_frozen_fights.txt, and any fight whose clip is listed in
phase3_labels/NEW_TEST_FIGHTS.md is dropped, so the clean new-fight test stays clean.
arm_reader.py and clip_details_try.py are imported, not edited.

Selection rule (written before any variant was run, 2026-12-08): the baseline is frozen unchanged unless a variant
beats it by >= 0.05 kappa AND its ROC-AUC 95% range stays above 0.50; a tie keeps the simpler version. The winner of
N tries is optimistic; the paired bootstrap share P(gain > 0) is reported to show how much is noise.
"""
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf")]
import arm_reader as ar  # noqa: E402
import clip_details_try as cd  # noqa: E402
import state_model as sm  # noqa: E402

FROZEN = set(cd.FROZEN.read_text(encoding="utf-8").split())
NEW_CLIPS = set(re.findall(r"`([^`]+\.mp4)`", (ROOT / "phase3_labels/NEW_TEST_FIGHTS.md").read_text(encoding="utf-8")))
KEY, POS, NEG = cd.FLAT
N_BOOT = 2000


def rows_frozen():
    rows = cd.load_rows()
    return {k: r for k, r in rows.items() if r["fight_id"] in FROZEN and r["video_url"] not in NEW_CLIPS}


def load(folder, only=None):
    rows = rows_frozen()
    X, Xm, key, el, _ = cd.from_pair(rows, folder, only)
    X, Xm, key, el = map(np.array, (X, Xm, key, el))

    def value(row, t):
        v = sm.state_at(row, t).get(KEY, "")
        return 1 if v in POS else 0 if v in NEG else -1

    y = np.array([value(rows[k], max(0.0, e)) for k, e in zip(key, el)])
    truth = {k: value(rows[k], 2.0) for k in np.unique(key)}
    return rows, X, Xm, key, el, y, truth


def cv_probs(rows, X, Xm, key, el, y, C):
    grp = ar.attacker_groups(rows, key)
    p = np.full(len(y), np.nan)
    for g in np.unique(grp):
        te = (grp == g) & (y >= 0)
        tr = (grp != g) & (y >= 0) & (el >= 0)
        if te.any():
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
            m.fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
            p[te] = (m.predict_proba(X[te])[:, 1] + m.predict_proba(Xm[te])[:, 1]) / 2
    return p


def per_attempt(rows, key, el, p, truth, win=(1.0, 4.0), pool=np.mean):
    out = {}
    for a in np.unique(key):
        hi = win[1] if win[1] is not None else float(rows[a]["video_time_end"]) - float(rows[a]["video_time_start"])
        w = (key == a) & (el >= win[0]) & (el <= hi) & ~np.isnan(p)
        if w.any() and truth[a] >= 0:
            out[a] = (rows[a]["fight_id"], truth[a], pool(p[w]))
    return out


def metrics(d):
    t = np.array([v[1] for v in d.values()]); s = np.array([v[2] for v in d.values()])
    return roc_auc_score(t, s), cohen_kappa_score(t, s > 0.5)


def boot(d, base=None):
    """Fight bootstrap: AUC 95% range, and (if base) share of resamples where AUC and kappa beat the base,
    on the attempts both score."""
    ks = sorted(set(d) & set(base)) if base else sorted(d)
    f = np.array([d[k][0] for k in ks]); t = np.array([d[k][1] for k in ks]); s = np.array([d[k][2] for k in ks])
    sb = np.array([base[k][2] for k in ks]) if base else None
    rng, fights, A, GA, GK = np.random.default_rng(0), np.unique(f), [], [], []
    for _ in range(N_BOOT):
        i = np.concatenate([np.where(f == x)[0] for x in rng.choice(fights, len(fights))])
        if 0 < t[i].sum() < len(i):
            a = roc_auc_score(t[i], s[i]); A.append(a)
            if base:
                GA.append(a - roc_auc_score(t[i], sb[i]))
                GK.append(cohen_kappa_score(t[i], s[i] > 0.5) - cohen_kappa_score(t[i], sb[i] > 0.5))
    lo, hi = np.percentile(A, [2.5, 97.5])
    return lo, hi, (np.mean(np.array(GA) > 0) if base else np.nan), (np.mean(np.array(GK) > 0) if base else np.nan)


def line(name, d, base):
    auc, k = metrics(d)
    lo, hi, pa, pk = boot(d, base)
    n = len(d); fl = sum(v[1] for v in d.values()); nf = len({v[0] for v in d.values()})
    bk = metrics({a: base[a] for a in d if a in base})[1] if base else np.nan
    print(f"| {name} | {n} / {nf} ({fl} flat) | {auc:.2f} ({lo:.2f} to {hi:.2f}) | {k:.2f} | "
          f"{k - bk:+.2f} | {pa:.0%} | {pk:.0%} |", flush=True)


def main():
    rows, X, Xm, key, el, y, truth = load(cd.ROOT / "data/attempt_clf/clips_crop")
    print(f"frozen fights {len(FROZEN)}, new-test clips excluded {len(NEW_CLIPS)}, "
          f"attempts with a label {sum(v >= 0 for v in truth.values())}")
    print("| Variant | Attempts / fights | ROC-AUC (95%) | kappa | kappa vs base | P(AUC gain>0) | P(kappa gain>0) |")
    print("|---|---|---|---|---|---|---|")
    p01 = cv_probs(rows, X, Xm, key, el, y, 0.1)
    base = per_attempt(rows, key, el, p01, truth)
    line("V0 baseline (frozen recipe)", base, None)
    line("V1 window 0-4 s", per_attempt(rows, key, el, p01, truth, (0.0, 4.0)), base)
    line("V2 window 1-6 s", per_attempt(rows, key, el, p01, truth, (1.0, 6.0)), base)
    line("V3 whole attempt (0 s to end)", per_attempt(rows, key, el, p01, truth, (0.0, None)), base)
    line("V4 median, 1-4 s", per_attempt(rows, key, el, p01, truth, pool=np.median), base)
    line("V5 C = 0.03", per_attempt(rows, key, el, cv_probs(rows, X, Xm, key, el, y, 0.03), truth), base)
    line("V6 C = 1", per_attempt(rows, key, el, cv_probs(rows, X, Xm, key, el, y, 1.0), truth), base)
    # side check, not a candidate: crop + whole frame joined, 42-clip subset, vs crop alone on the same clips
    only = {p.name[:-4] for p in cd.FRAMES.glob("*.npz")}
    r2, Xc, Xcm, kc, ec, yc, tc = load(cd.ROOT / "data/attempt_clf/clips_crop", only)
    _, Xf, Xfm, kf, ef, yf, tf = load(cd.FRAMES, only)
    sub = per_attempt(r2, kc, ec, cv_probs(r2, Xc, Xcm, kc, ec, yc, 0.1), tc)
    line("S0 crop alone, 42-clip subset", sub, None)
    # match frames by attempt and nearest time (both 2 fps over the same windows)
    J, Jm, jk, je, jy = [], [], [], [], []
    for i in range(len(kc)):
        c = np.where(kf == kc[i])[0]
        if len(c):
            j = c[np.argmin(np.abs(ef[c] - ec[i]))]
            if abs(ef[j] - ec[i]) <= 0.3:
                J.append(np.r_[Xc[i], Xf[j]]); Jm.append(np.r_[Xcm[i], Xfm[j]]); jk.append(kc[i]); je.append(ec[i]); jy.append(yc[i])
    J, Jm, jk, je, jy = map(np.array, (J, Jm, jk, je, jy))
    line("S1 crop + whole frame joined", per_attempt(r2, jk, je, cv_probs(r2, J, Jm, jk, je, jy, 0.1), tc), sub)


if __name__ == "__main__":
    main()
