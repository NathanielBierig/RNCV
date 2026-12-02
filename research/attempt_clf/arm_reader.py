"""Arm reader: is the choking arm under the chin or over the jaw? Setup FROZEN 2026-12-02.

    python -I research/attempt_clf/arm_reader.py            -> reports/arm_reader.md
    python -I research/attempt_clf/arm_reader.py --freeze   also saves the current attempts as the training set
                                                            (arm_frozen_fights.txt, committed), so later
                                                            fights can be scored once as a clean test
    python -I research/attempt_clf/arm_reader.py --new      scores it on fights not in that list -> reports/arm_new_fights.md

Input: the neck crops of labeled attempts (tools/save_neck_crops.py), so the attempt window is given.
Setup: CLIP ViT-B-32 features (crop and mirrored crop), logistic regression C=0.1 with balanced classes, no
training crops from before the attempt, attempt score = mean over seconds 1-4, cut-off 0.5. Fights that share an
attacker are held out together. Do not tune any of this on the results; a change needs a new dated version.
Note: the setup was chosen after seeing a first weaker result on the same attempts, so the cross-validated score
is somewhat optimistic. The --new score is the clean one.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf")]
import factor_neck as fn  # noqa: E402
import state_model as sm  # noqa: E402
from factor_pilot import FACTORS  # noqa: E402

FROZEN = ROOT / "research/attempt_clf/arm_frozen_fights.txt"
KEY, POS, NEG = FACTORS["arm under the chin (vs over the jaw)"]
C, WINDOW, N_BOOT, N_SHUFFLE = 0.1, (1.0, 4.0), 2000, 200


def load():
    rows = {"|".join([r["fight_id"], r["round"], r["video_url"], r["video_time_start"]]): r
            for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8"))
            if "excluded_" not in r["notes"]}
    X, Xm, key, el = [], [], [], []
    for d in sorted(p for p in fn.CROPS.iterdir() if (p / "index.csv").exists()):
        idx = list(csv.DictReader(open(d / "index.csv", encoding="utf-8")))
        if not idx:
            continue
        a, b = fn.features(d)
        for n, r in enumerate(idx):
            if r["row_key"] in rows:
                X.append(a[n]); Xm.append(b[n]); key.append(r["row_key"])
                el.append(float(r["t"]) - float(rows[r["row_key"]]["video_time_start"]))
    X, Xm, key, el = map(np.array, (X, Xm, key, el))

    def value(row, t):
        v = sm.state_at(row, t).get(KEY, "")
        return 1 if v in POS else 0 if v in NEG else -1

    y = np.array([value(rows[k], max(0.0, e)) for k, e in zip(key, el)])
    truth = {k: value(rows[k], 2.0) for k in np.unique(key)}
    return rows, X, Xm, key, el, y, truth


def groups(rows, keys):
    """Union of fights and attackers: no attacker appears on both sides of a split."""
    par = {}

    def find(a):
        while par.setdefault(a, a) != a:
            a = par[a]
        return a

    for k in keys:
        par[find("f" + rows[k]["fight_id"])] = find("a" + rows[k]["attacker"])
    return np.array([find("f" + rows[k]["fight_id"]) for k in keys])


def fit_predict(X, Xm, y, tr, te):
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    m.fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
    return (m.predict_proba(X[te])[:, 1] + m.predict_proba(Xm[te])[:, 1]) / 2


def attempts(rows, key, el, p, truth):
    """(fight_id, label, score) per attempt that has a label at 2 s and crops in the window."""
    out = []
    for a in np.unique(key):
        w = (key == a) & (el >= WINDOW[0]) & (el <= WINDOW[1]) & ~np.isnan(p)
        if w.any() and truth[a] >= 0:
            out.append((rows[a]["fight_id"], truth[a], p[w].mean()))
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]))


def summary(f, t, s):
    rng, fights, boot = np.random.default_rng(0), np.unique(f), []
    for _ in range(N_BOOT):
        i = np.concatenate([np.where(f == x)[0] for x in rng.choice(fights, len(fights))])
        if 0 < t[i].sum() < len(i):
            boot.append(roc_auc_score(t[i], s[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    guess = s > 0.5
    return {"n": len(t), "fights": len(fights), "under": int(t.sum()),
            "auc": roc_auc_score(t, s), "lo": lo, "hi": hi, "kappa": cohen_kappa_score(t, guess),
            "acc": (guess == t).mean(), "common": max(t.mean(), 1 - t.mean()),
            "bal": (guess[t == 1].mean() + (~guess[t == 0]).mean()) / 2}


def cross_validate(rows, X, Xm, key, el, y, truth, grp):
    p = np.full(len(y), np.nan)
    for g in np.unique(grp):
        te = (grp == g) & (y >= 0)
        tr = (grp != g) & (y >= 0) & (el >= 0)
        if te.any():
            p[te] = fit_predict(X, Xm, y, tr, te)
    return attempts(rows, key, el, p, truth)


def shuffled(rows, X, Xm, key, el, y, truth, grp):
    """Same pipeline with the attempts' labels shuffled among attempts. It should land near 0.5."""
    rng, ids, aucs = np.random.default_rng(1), sorted(truth), []
    for _ in range(N_SHUFFLE):
        vals = rng.permutation([truth[i] for i in ids])
        fake = {i: int(v) for i, v in zip(ids, vals)}
        yf = np.array([fake[k] for k in key])
        _, t, s = cross_validate(rows, X, Xm, key, el, yf, fake, grp)
        aucs.append(roc_auc_score(t, s))
    return np.array(aucs)


def block(title, m):
    return "\n".join([f"## {title}", "", f"{m['n']} attempts, {m['fights']} fights ({m['under']} under the chin).", "",
                      "| Measure | Result | Compare with |", "|---|---|---|",
                      f"| Ranking score (ROC-AUC) | {m['auc']:.2f} (95% {m['lo']:.2f} to {m['hi']:.2f}) | 0.50 guessing |",
                      f"| Agreement with the hand label (kappa) | {m['kappa']:.2f} | 0 guessing; bar 0.40 |",
                      f"| Average of the two hit rates | {m['bal']:.0%} | 50% guessing |",
                      f"| Plain accuracy | {m['acc']:.0%} | {m['common']:.0%} always saying the common answer |", ""])


def main():
    rows, X, Xm, key, el, y, truth = load()
    if "--new" in sys.argv:
        old = set(FROZEN.read_text(encoding="utf-8").split("\n"))
        new = np.array([rows[k]["fight_id"] not in old for k in key])    # by fight: re-timed labels stay old
        if not new.any():
            print("no new fights with crops since --freeze"); return
        new_attackers = {rows[k]["attacker"] for k in key[new]}
        tr = ~new & (y >= 0) & (el >= 0) & np.array([rows[k]["attacker"] not in new_attackers for k in key])
        p = np.full(len(y), np.nan)
        p[new & (y >= 0)] = fit_predict(X, Xm, y, tr, new & (y >= 0))
        f, t, s = attempts(rows, key, el, p, truth)
        if not 0 < t.sum() < len(t):
            text = f"{len(t)} new attempts, all one class: no ranking score. Computer {(s > 0.5).astype(int).tolist()}, label {t.tolist()}."
        else:
            text = block("New fights, scored once", summary(f, t, s))
        (ROOT / "reports/arm_new_fights.md").write_text(f"# Arm reader on fights it never saw\n\n{text}\n", encoding="utf-8")
        print(text)
        return
    grp = groups(rows, key)
    cv = summary(*cross_validate(rows, X, Xm, key, el, y, truth, grp))
    sh = shuffled(rows, X, Xm, key, el, y, truth, grp)
    p_value = (1 + (sh >= cv["auc"]).sum()) / (1 + len(sh))
    text = "\n".join([
        "# Arm reader: under the chin or over the jaw", "",
        "Generated by `research/attempt_clf/arm_reader.py` (setup frozen 2026-12-02). The attempt window is given by "
        "hand; the computer finds the heads, crops them and reads the picture. Each attacker is scored by a model "
        "that never saw them attack.", "",
        block("Cross-validated", cv),
        f"**Shuffled-label check** ({N_SHUFFLE} runs): mean {sh.mean():.2f}, highest {sh.max():.2f}; "
        f"share reaching the real score (p-value) {p_value:.3f}. "
        "A mean near 0.50 means the pipeline doesn't leak answers.", "",
        "**Limits:** the setup was chosen after a weaker first result on these same attempts, so this score is "
        "somewhat optimistic. One person's labels, a finish-enriched sample, and no raw-video test yet.", ""])
    (ROOT / "reports/arm_reader.md").write_text(text, encoding="utf-8")
    print(text)
    if "--freeze" in sys.argv:
        fights = sorted({rows[k]["fight_id"] for k in truth})
        FROZEN.write_text("\n".join(fights), encoding="utf-8")
        print(f"froze {len(fights)} fights, {len(truth)} attempts")


if __name__ == "__main__":
    main()
