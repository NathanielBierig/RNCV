"""Freeze the choke-on light (issue #18, issue #22 step 0) and make its timelines for the new-fight test.

    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/choke_light_freeze.py fit
        Training fights only, cached features only. Writes research/attempt_clf/choke_light_freeze.json and the model
        data/attempt_clf/choke_light/frozen_model.npz (local). Prints training-fight numbers only.
    ... choke_light_freeze.py apply <clip> [start end] [--out DIR]
        Whole clip (or start..end s) at 1 frame/s: pose -> neck crop -> CLIP ViT-B-16 (normal + mirrored) -> frozen
        model -> timeline. Writes <DIR>/<clip>.npz (default data/attempt_clf/choke_light/frozen/) with t, score, lit,
        filled. Prints counts only, never compares with labels.
    ... choke_light_freeze.py check <training clip> <start> <end>
        Pipeline check on a TRAINING clip: recomputes crops + features for start..end and compares the frozen model's
        score with the score from the cached Part 2 crops at the same seconds.

Recipe (fixed 2026-12-08, before any new-fight score was seen): the Part 3 combination of reports/clip_choke_start.md.
  - CLIP ViT-B-16 (laion2b_s34b_b88k) on the neck crop; logistic regression C=0.1, balanced, on standardized features,
    trained on normal + mirrored crops; score = mean of the normal and mirrored crop's scores.
  - 1-s grid: each whole second takes the crop within 0.5 s (if any); smoothed score = mean of the available crop
    scores in the last 3 grid seconds (t-2, t-1, t); none available -> filled: score FILL, light off.
  - Two cutoffs: turn on above cutoff_on, stay on while above cutoff_off. The 2-s minimum is applied by the scorer.
  - Cutoffs from OUT-OF-FOLD scores (leave-one-fight-out) of the training fights, not in-sample (in-sample scores
    are over-confident: reports/choke_light_fusion.md). cutoff_off = 10th percentile of training choke seconds;
    cutoff_on = the lowest of the 30th..90th percentiles (steps of 10) whose training false positives are at most
    1.0 per minute, measured with newfight_test.light_metrics itself (so the freeze is judged the way the test will
    judge it). FILL = 1st percentile of training no-choke seconds.
Training fights = every fight with cached crops, minus the test fights (phase3_labels/NEW_TEST_FIGHTS.md) and minus any
fight whose attacker also attacks in a test fight (as the readers do).
Not used, and why: pose cue and tight crop (no results yet when frozen), fusion with the detector (needs detector
scores, which the test contract does not take, and it only tied the detector alone).
UFC pixels stay local (data/ is git-ignored).
"""
import csv
import collections
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/attempt_clf"), str(ROOT / "src"), str(ROOT / "tools")]
SP = ROOT / "data/attempt_clf/choke_light"
FREEZE = ROOT / "research/attempt_clf/choke_light_freeze.json"
MODEL = SP / "frozen_model.npz"
OUT = SP / "frozen"
LABELS = ROOT / "phase3_labels/labels.csv"
ARCH, PRE, C = "ViT-B-16", "laion2b_s34b_b88k", 0.1
PCTS, OFF_PCT, FILL_PCT, FP_TARGET = (30, 40, 50, 60, 70, 80, 90), 10, 1, 1.0


# ------------------------------------------------------------------------------------------------ shared
def label_rows():
    return list(csv.DictReader(open(LABELS, encoding="utf-8")))


def test_clips():
    import newfight_test as nt
    return {c for c, _ in nt.table()}


def excluded_fights(rows, tests):
    """Test fights plus fights whose attacker also attacks in a test fight."""
    tf = {r["fight_id"] for r in rows if r["video_url"] in tests}
    att = {r["attacker"] for r in rows if r["video_url"] in tests and r["sub_type"] == "rnc"}
    shared = {r["fight_id"] for r in rows if r["attacker"] in att and r["sub_type"] == "rnc"}
    return tf | shared


def timeline(t_crop, s_crop, t0, t1):
    """1-s grid over [t0, t1]; returns grid t, smoothed score (NaN where filled), filled mask."""
    g = np.arange(np.ceil(t0), np.floor(t1) + 1, 1.0)
    raw = np.full(len(g), np.nan)
    if len(t_crop):
        o = np.argsort(t_crop); tc, sc = np.asarray(t_crop)[o], np.asarray(s_crop)[o]
        k = np.clip(np.searchsorted(tc, g), 1, len(tc) - 1) if len(tc) > 1 else np.zeros(len(g), int)
        for j, x in enumerate(g):
            best = None
            for kk in {int(k[j]) - 1, int(k[j])} if len(tc) > 1 else {0}:
                if 0 <= kk < len(tc) and abs(tc[kk] - x) <= 0.5 and (best is None or abs(tc[kk] - x) < abs(tc[best] - x)):
                    best = kk
            if best is not None:
                raw[j] = sc[best]
    sm = np.full(len(g), np.nan)
    for j in range(len(g)):
        w = raw[max(0, j - 2): j + 1]
        if np.isfinite(w).any():
            sm[j] = np.nanmean(w)
    return g, sm, ~np.isfinite(sm)


def lit_from(sm, filled, on, off):
    lit, state = np.zeros(len(sm), np.int8), False
    for j, v in enumerate(sm):
        if filled[j]:
            state = False
        else:
            state = (v > on) if not state else (v > off)
        lit[j] = state
    return lit


# ------------------------------------------------------------------------------------------------ fit
def fit():
    from sklearn.linear_model import LogisticRegression
    import newfight_test as nt
    rows = label_rows()
    tests = test_clips()
    excl = excluded_fights(rows, tests)
    rnc = collections.defaultdict(list)
    for r in rows:
        if r["sub_type"] == "rnc":
            rnc[r["video_url"]].append(r)
    spans_all = collections.defaultdict(list)
    for r in rows:
        spans_all[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))
    z = np.load(SP / "feats_light.npz", allow_pickle=True)
    order = {str(p): k for k, p in enumerate(z["p"])}
    F = []                                                   # same frame set as Part 3 (choke_light_retest.py)
    for clip, rs in sorted(rnc.items()):
        if clip in tests or rs[0]["fight_id"] in excl:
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
    ix = np.array([order[f[2]] for f in F])
    X = np.load(SP / "feats_b16.npy")[ix]
    Xf = np.load(SP / "feats_b16_flip.npy")[ix]
    y = np.array([f[3] for f in F])
    fight = np.array([f[4] for f in F]); clip = np.array([f[0] for f in F]); t = np.array([f[1] for f in F])
    fights = sorted(set(fight))
    assert not (set(fights) & excl) and not (set(clip) & tests)
    print(f"training: {len(fights)} fights, {len(set(clip))} clips, {len(F)} crops ({y.sum()} choke)", flush=True)

    def train(m):
        A = np.vstack([X[m], Xf[m]]); b = np.concatenate([y[m], y[m]])
        mu, sd = A.mean(0), A.std(0) + 1e-6
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit((A - mu) / sd, b)
        return mu, sd, clf.coef_[0], clf.intercept_[0]

    def score(m, P):
        mu, sd, w, b0 = P
        return (((X[m] - mu) / sd) @ w + b0 + ((Xf[m] - mu) / sd) @ w + b0) / 2

    S = np.zeros(len(F))
    for k, g in enumerate(fights):                            # out-of-fold scores
        te = fight == g
        S[te] = score(te, train(~te))
        print(f"  fold {k + 1}/{len(fights)}", flush=True)

    TL, pos_s, neg_s = {}, [], []
    for c in sorted(set(clip)):
        m = clip == c
        g, sm, filled = timeline(t[m], S[m], t[m].min(), t[m].max())
        TL[c] = (g, sm, filled)
        near = np.zeros(len(g), bool); inside = np.zeros(len(g), bool)
        for a, b in spans_all[c]:
            near |= (g >= a - nt.NOCHOKE_BUF) & (g <= b + nt.NOCHOKE_BUF)
        for r in rnc[c]:
            inside |= (g >= float(r["video_time_start"])) & (g <= float(r["video_time_end"]))
        pos_s.append(sm[inside & ~filled]); neg_s.append(sm[~near & ~filled])
    P, N = np.concatenate(pos_s), np.concatenate(neg_s)
    off, fill = float(np.percentile(P, OFF_PCT)), float(np.percentile(N, FILL_PCT))
    by = {c: rows_c for c, rows_c in ((c, [r for r in rows if r["video_url"] == c]) for c in TL)}
    sweep, chosen = [], None
    for p in PCTS:
        on = float(np.percentile(P, p))
        tl = {c: (g, np.where(fl, fill, sm), lit_from(sm, fl, on, min(off, on))) for c, (g, sm, fl) in TL.items()}
        m = nt.light_metrics(tl, by)
        sweep.append({"on_pct": p, "cutoff_on": on, **{k: float(v) for k, v in m.items() if k != "pass"}})
        print(f"  on = {p}th pct: fp/min {m['fp_per_min']:.2f}, caught {m['caught']:.0%}, auc {m.get('auc', 0):.3f}",
              flush=True)
        if chosen is None and m["fp_per_min"] <= FP_TARGET:
            chosen = sweep[-1]
    if chosen is None:
        chosen = sweep[-1]
    n_filled = int(sum(fl.sum() for _, _, fl in TL.values())); n_grid = int(sum(len(g) for g, _, _ in TL.values()))

    mu, sd, w, b0 = train(np.ones(len(F), bool))             # the frozen model: all training fights
    np.savez(MODEL, mu=mu, sd=sd, w=w, b=b0)
    note = {
        "date": str(date.today()),
        "recipe": "Part 3 combination (reports/clip_choke_start.md): CLIP ViT-B-16 neck crop, LR C=0.1 balanced, trained "
                  "on normal + mirrored crops, score = mean of normal and mirrored; 1-s grid, trailing 3-s mean; two "
                  "cutoffs; 2-s minimum applied by the scorer. Cutoffs from out-of-fold training scores, on-cutoff = "
                  f"lowest of the {PCTS[0]}th-{PCTS[-1]}th percentiles of training choke seconds with training false "
                  f"positives <= {FP_TARGET}/min (newfight_test.light_metrics); off-cutoff = {OFF_PCT}th percentile.",
        "train_fights": fights,
        "excluded_fights": sorted(excl),
        "cutoff_on": chosen["cutoff_on"],
        "cutoff_off": min(off, chosen["cutoff_on"]),
        "on_percentile": chosen["on_pct"],
        "fill_score": fill,
        "fill_rule": "a grid second with no crop in its last 3 s gets score = fill_score (1st percentile of training "
                     "no-choke seconds) and light off",
        "training_out_of_fold": chosen,
        "training_sweep": sweep,
        "training_filled_seconds": [n_filled, n_grid],
        "model": MODEL.relative_to(ROOT).as_posix(),
        "clip_model": [ARCH, PRE],
        "not_used": "pose cue and tight crop (no results when frozen); fusion with the detector (contract takes no "
                    "detector scores; it only tied the detector alone)",
    }
    json.dump(note, open(FREEZE, "w"), indent=1)
    print("frozen:", {k: note[k] for k in ("date", "cutoff_on", "cutoff_off", "on_percentile", "fill_score")})
    print("training (out-of-fold):", {k: round(v, 3) for k, v in chosen.items() if isinstance(v, float)})


# ------------------------------------------------------------------------------------------------ apply
class Light:
    def __init__(self):
        import open_clip, torch
        self.torch = torch
        self.model, _, self.prep = open_clip.create_model_and_transforms(ARCH, pretrained=PRE)
        self.model.eval()
        m = np.load(MODEL)
        self.mu, self.sd, self.w, self.b = m["mu"], m["sd"], m["w"], float(m["b"])

    def feats(self, crops):
        from PIL import Image, ImageOps
        torch = self.torch
        out = [[], []]
        for k in range(0, len(crops), 32):
            ims = [Image.fromarray(c[..., ::-1]) for c in crops[k:k + 32]]
            for j, flip in enumerate((False, True)):
                with torch.no_grad():
                    e = self.model.encode_image(torch.stack([self.prep(ImageOps.mirror(i) if flip else i) for i in ims]))
                out[j].append((e / e.norm(dim=-1, keepdim=True)).numpy())
        return np.concatenate(out[0]), np.concatenate(out[1])

    def score(self, X, Xf):
        return (((X - self.mu) / self.sd) @ self.w + self.b + ((Xf - self.mu) / self.sd) @ self.w + self.b) / 2


def crops_1fps(path, t0=0.0, t1=None):
    """Neck crops at 1 frame/s, same steps as save_nochoke_crops.py (JPEG round trip included)."""
    import cv2
    from referee import referee_score
    from save_neck_crops import neck_square
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    ts, crops, nxt, last = [], [], t0, t0
    while True:
        ok = cap.grab()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or (t1 is not None and t > t1):
            break
        last = t
        if t < nxt:
            continue
        nxt = t + 1.0
        _, f = cap.retrieve()
        k, s = det(f, nms_thr=0.65, score_thr=0.25)
        b = det.last_boxes
        fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= 0.6]
        if not fighters:
            continue
        top = b[fighters[0]]
        keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
        sq = neck_square(k, s, b, keep)
        if sq is None:
            continue
        cx, cy, half = sq
        H, W = f.shape[:2]
        x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        im = cv2.resize(f[y0:y1, x0:x1], (224, 224))
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
        ts.append(t); crops.append(im)
    cap.release()
    return np.array(ts), crops, last


def apply(clip, t0=0.0, t1=None, out=OUT):
    import attempt_clf as ac
    note = json.load(open(FREEZE))
    ts, crops, last = crops_1fps(ac.clip_path(clip), t0, t1)
    L = Light()
    s = L.score(*L.feats(crops)) if crops else np.array([])
    g, sm, filled = timeline(ts, s, t0, t1 if t1 is not None else last)
    lit = lit_from(sm, filled, note["cutoff_on"], note["cutoff_off"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{clip}.npz", t=g, score=np.where(filled, note["fill_score"], sm), lit=lit, filled=filled)
    print(f"{clip}: {len(g)} s, {len(crops)} crops, {int(filled.sum())} filled seconds (no labels compared)")


def check(clip, t0, t1):
    """Training clip only: new pipeline vs cached Part 2 crops at the same seconds."""
    import attempt_clf as ac
    assert clip not in test_clips()
    ts, crops, _ = crops_1fps(ac.clip_path(clip), t0, t1)
    L = Light()
    s_new = L.score(*L.feats(crops))
    old = []
    for base in ("data/crops_neg", "data/crops"):
        d = ROOT / base / clip
        if (d / "index.csv").exists():
            old += [(float(i["t"]), d / i["file"]) for i in csv.DictReader(open(d / "index.csv"))]
    import cv2
    pairs = []
    for t, s in zip(ts, s_new):
        near = [p for p in old if abs(p[0] - t) <= 0.1]
        if near:
            pairs.append((s, near[0][1]))
    if not pairs:
        print("no matching cached crops in that range"); return
    sc_old = L.score(*L.feats([cv2.imread(str(p)) for _, p in pairs]))
    a = np.array([p[0] for p in pairs])
    print(f"{len(pairs)} matched seconds: corr {np.corrcoef(a, sc_old)[0, 1]:.3f}, "
          f"mean |diff| {np.abs(a - sc_old).mean():.3f}, score sd {sc_old.std():.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fit"]:
        fit()
    elif a[:1] == ["apply"] and len(a) >= 2:
        out = Path(a[a.index("--out") + 1]) if "--out" in a else OUT
        nums = [float(x) for x in a[2:] if x.replace(".", "").isdigit()]
        apply(a[1], *(nums[:2] if len(nums) >= 2 else []), out=out)
    elif a[:1] == ["check"] and len(a) == 4:
        check(a[1], float(a[2]), float(a[3]))
    else:
        sys.exit(__doc__)
