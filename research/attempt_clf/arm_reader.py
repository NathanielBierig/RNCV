"""Arm reader: is the choking arm under the chin or over the jaw? Setup FROZEN 2026-12-02.
2026-12-09: names and docstrings only (#13); outputs identical.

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


def load_neck_crops():
    """Load every labeled neck crop with its CLIP features.

    Returns (rows by attempt key, feats, mirrored feats, attempt key per crop, seconds into the attempt per crop,
    arm label per crop (1 under the chin, 0 over the jaw, -1 unknown), arm label per attempt at 2 s)."""
    rows = {"|".join([r["fight_id"], r["round"], r["video_url"], r["video_time_start"]]): r
            for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8"))
            if "excluded_" not in r["notes"]}
    feats, feats_mirrored, attempt_key, secs_in = [], [], [], []
    for crop_dir in sorted(p for p in fn.CROPS.iterdir() if (p / "index.csv").exists()):
        index = list(csv.DictReader(open(crop_dir / "index.csv", encoding="utf-8")))
        if not index:
            continue
        dir_feats, dir_feats_mirrored = fn.features(crop_dir)
        for n, r in enumerate(index):
            if r["row_key"] in rows:
                feats.append(dir_feats[n]); feats_mirrored.append(dir_feats_mirrored[n]); attempt_key.append(r["row_key"])
                secs_in.append(float(r["t"]) - float(rows[r["row_key"]]["video_time_start"]))
    feats, feats_mirrored, attempt_key, secs_in = map(np.array, (feats, feats_mirrored, attempt_key, secs_in))

    def arm_value(row, t):
        """The labeled arm position at t seconds into the attempt: 1 under the chin, 0 over the jaw, -1 unknown."""
        v = sm.state_at(row, t).get(KEY, "")
        return 1 if v in POS else 0 if v in NEG else -1

    arm_label = np.array([arm_value(rows[k], max(0.0, s)) for k, s in zip(attempt_key, secs_in)])
    attempt_label = {k: arm_value(rows[k], 2.0) for k in np.unique(attempt_key)}
    return rows, feats, feats_mirrored, attempt_key, secs_in, arm_label, attempt_label


def attacker_groups(rows, keys):
    """Union of fights and attackers: no attacker appears on both sides of a split."""
    parent = {}

    def root_of(a):
        """Follow the parent links to the group's root."""
        while parent.setdefault(a, a) != a:
            a = parent[a]
        return a

    for k in keys:
        parent[root_of("f" + rows[k]["fight_id"])] = root_of("a" + rows[k]["attacker"])
    return np.array([root_of("f" + rows[k]["fight_id"]) for k in keys])


def train_and_score(feats, feats_mirrored, labels, train, test):
    """Train on the `train` crops (and their mirror images); return the mean of the crop and mirror scores for `test`."""
    model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    model.fit(np.vstack([feats[train], feats_mirrored[train]]), np.r_[labels[train], labels[train]])
    return (model.predict_proba(feats[test])[:, 1] + model.predict_proba(feats_mirrored[test])[:, 1]) / 2


def attempt_scores(rows, attempt_key, secs_in, scores, attempt_label):
    """(fight_id, label, score) per attempt that has a label at 2 s and crops in the window."""
    out = []
    for attempt in np.unique(attempt_key):
        in_window = ((attempt_key == attempt) & (secs_in >= WINDOW[0]) & (secs_in <= WINDOW[1])
                     & ~np.isnan(scores))
        if in_window.any() and attempt_label[attempt] >= 0:
            out.append((rows[attempt]["fight_id"], attempt_label[attempt], scores[in_window].mean()))
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]))


def score_summary(fight_ids, labels, scores):
    """Ranking score with a by-fight bootstrap range, kappa, accuracy and balanced accuracy at the 0.5 cut-off."""
    rng, fights, boot = np.random.default_rng(0), np.unique(fight_ids), []
    for _ in range(N_BOOT):
        drawn = np.concatenate([np.where(fight_ids == x)[0] for x in rng.choice(fights, len(fights))])
        if 0 < labels[drawn].sum() < len(drawn):
            boot.append(roc_auc_score(labels[drawn], scores[drawn]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    says_under = scores > 0.5
    return {"n": len(labels), "fights": len(fights), "under": int(labels.sum()),
            "auc": roc_auc_score(labels, scores), "lo": lo, "hi": hi, "kappa": cohen_kappa_score(labels, says_under),
            "acc": (says_under == labels).mean(), "common": max(labels.mean(), 1 - labels.mean()),
            "bal": (says_under[labels == 1].mean() + (~says_under[labels == 0]).mean()) / 2}


def cross_validate(rows, feats, feats_mirrored, attempt_key, secs_in, arm_label, attempt_label, group_of):
    """Score each attacker group with a model trained on the other groups; returns attempt_scores()."""
    scores = np.full(len(arm_label), np.nan)
    for group in np.unique(group_of):
        test = (group_of == group) & (arm_label >= 0)
        train = (group_of != group) & (arm_label >= 0) & (secs_in >= 0)
        if test.any():
            scores[test] = train_and_score(feats, feats_mirrored, arm_label, train, test)
    return attempt_scores(rows, attempt_key, secs_in, scores, attempt_label)


def shuffled_label_check(rows, feats, feats_mirrored, attempt_key, secs_in, arm_label, attempt_label, group_of):
    """Same pipeline with the attempts' labels shuffled among attempts. It should land near 0.5."""
    rng, ids, aucs = np.random.default_rng(1), sorted(attempt_label), []
    for _ in range(N_SHUFFLE):
        shuffled = rng.permutation([attempt_label[i] for i in ids])
        fake = {i: int(v) for i, v in zip(ids, shuffled)}
        fake_arm_label = np.array([fake[k] for k in attempt_key])
        _, labels, scores = cross_validate(rows, feats, feats_mirrored, attempt_key, secs_in, fake_arm_label, fake,
                                           group_of)
        aucs.append(roc_auc_score(labels, scores))
    return np.array(aucs)


def report_section(title, m):
    """A markdown section with the score table for one score_summary() result."""
    return "\n".join([f"## {title}", "", f"{m['n']} attempts, {m['fights']} fights ({m['under']} under the chin).", "",
                      "| Measure | Result | Compare with |", "|---|---|---|",
                      f"| Ranking score (ROC-AUC) | {m['auc']:.2f} (95% {m['lo']:.2f} to {m['hi']:.2f}) | 0.50 guessing |",
                      f"| Agreement with the hand label (kappa) | {m['kappa']:.2f} | 0 guessing; bar 0.40 |",
                      f"| Average of the two hit rates | {m['bal']:.0%} | 50% guessing |",
                      f"| Plain accuracy | {m['acc']:.0%} | {m['common']:.0%} always saying the common answer |", ""])


def main():
    """Write the cross-validated report, or with --new score the fights not in the frozen list."""
    rows, feats, feats_mirrored, attempt_key, secs_in, arm_label, attempt_label = load_neck_crops()
    if "--new" in sys.argv:
        old = set(FROZEN.read_text(encoding="utf-8").split("\n"))
        new = np.array([rows[k]["fight_id"] not in old for k in attempt_key])    # by fight: re-timed labels stay old
        if not new.any():
            print("no new fights with crops since --freeze"); return
        new_attackers = {rows[k]["attacker"] for k in attempt_key[new]}
        train = (~new & (arm_label >= 0) & (secs_in >= 0)
                 & np.array([rows[k]["attacker"] not in new_attackers for k in attempt_key]))
        scores = np.full(len(arm_label), np.nan)
        scores[new & (arm_label >= 0)] = train_and_score(feats, feats_mirrored, arm_label, train, new & (arm_label >= 0))
        fight_ids, labels, attempt_score = attempt_scores(rows, attempt_key, secs_in, scores, attempt_label)
        if not 0 < labels.sum() < len(labels):
            text = (f"{len(labels)} new attempts, all one class: no ranking score. "
                    f"Computer {(attempt_score > 0.5).astype(int).tolist()}, label {labels.tolist()}.")
        else:
            text = report_section("New fights, scored once", score_summary(fight_ids, labels, attempt_score))
        (ROOT / "reports/arm_new_fights.md").write_text(f"# Arm reader on fights it never saw\n\n{text}\n", encoding="utf-8")
        print(text)
        return
    group = attacker_groups(rows, attempt_key)
    cv_result = score_summary(*cross_validate(rows, feats, feats_mirrored, attempt_key, secs_in, arm_label,
                                              attempt_label, group))
    shuffled_aucs = shuffled_label_check(rows, feats, feats_mirrored, attempt_key, secs_in, arm_label, attempt_label, group)
    p_value = (1 + (shuffled_aucs >= cv_result["auc"]).sum()) / (1 + len(shuffled_aucs))
    text = "\n".join([
        "# Arm reader: under the chin or over the jaw", "",
        "Generated by `research/attempt_clf/arm_reader.py` (setup frozen 2026-12-02). The attempt window is given by "
        "hand; the computer finds the heads, crops them and reads the picture. Each attacker is scored by a model "
        "that never saw them attack.", "",
        report_section("Cross-validated", cv_result),
        f"**Shuffled-label check** ({N_SHUFFLE} runs): mean {shuffled_aucs.mean():.2f}, highest {shuffled_aucs.max():.2f}; "
        f"share reaching the real score (p-value) {p_value:.3f}. "
        "A mean near 0.50 means the pipeline doesn't leak answers.", "",
        "**Limits:** the setup was chosen after a weaker first result on these same attempts, so this score is "
        "somewhat optimistic. One person's labels, a finish-enriched sample, and no raw-video test yet.", ""])
    (ROOT / "reports/arm_reader.md").write_text(text, encoding="utf-8")
    print(text)
    if "--freeze" in sys.argv:
        fights = sorted({rows[k]["fight_id"] for k in attempt_label})
        FROZEN.write_text("\n".join(fights), encoding="utf-8")
        print(f"froze {len(fights)} fights, {len(attempt_label)} attempts")


if __name__ == "__main__":
    main()
