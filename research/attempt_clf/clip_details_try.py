"""Speculative one-shot test (2026-12-07): the arm reader's recipe on three more details, each from its own crop.

    python -I research/attempt_clf/clip_details_try.py     -> prints results (reports/clip_details_try.md is written by hand)

Recipe imported unchanged from arm_reader.py (groups, fit_predict, attempts, summary): CLIP ViT-B-32 features of the
crop and its mirror, logistic regression C=0.1 balanced, no training frames before the attempt start, attempt score =
mean over seconds 1-4, cut-off 0.5, label at 2 s, held out by fight joined with attacker. No tuning.
  legs       control body_triangle vs two_hooks/one_hook/none   data/crops_legs/ (tools/save_leg_crops.py)
  flattened  opponent_flattened True vs False                    data/attempt_clf/clips_crop/*.npz (pair_crop, 2 fps)
  grip       rnc_style figure_four vs other grips                data/crops/ (tools/save_neck_crops.py)
Reads labels.csv only; writes only CLIP feature caches (feats.npz) inside data/crops_legs/<clip>/.

Follow-up for opponent flattened (2026-12-07, after the first run, same recipe):
    --extract-frames    whole-frame CLIP features (no crop) at 2 fps over each attempt window, clips on disk only
                        -> data/attempt_clf/clips_frame_try/<clip>.npz (local)
    flattened_frame     camera-angle check: the same test on the whole frame. If it scores as well as the fighter
    flattened_ondisk    crop (flattened_ondisk = fighter crop on the same clips), the reader may be seeing the
                        camera angle or scene rather than the posture.
    --freeze            saves the fights of the flattened test as its training set (flattened_frozen_fights.txt)
    --new               scores flattened once on the clips listed in phase3_labels/NEW_TEST_FIGHTS.md, trained on the
                        frozen fights only (needs their fighter-crop features from attempt_clf.py --crop)
                        -> reports/flattened_new_fights.md. The joint #22 run is research/attempt_clf/newfight_test.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf")]
import arm_reader as ar  # noqa: E402
import factor_neck as fn  # noqa: E402
import state_model as sm  # noqa: E402
from factor_pilot import FACTORS  # noqa: E402

DETAILS = {
    "legs": (FACTORS["body triangle (vs hooks / less)"], "crops", ROOT / "data/crops_legs"),
    "flattened": (("opponent_flattened", {"True"}, {"False"}), "pair", ROOT / "data/attempt_clf/clips_crop"),
    "grip": (FACTORS["figure-four (vs any other grip)"], "crops", ROOT / "data/crops"),
}
FLAT = ("opponent_flattened", {"True"}, {"False"})
FRAMES = ROOT / "data/attempt_clf/clips_frame_try"
DETAILS["flattened_frame"] = (FLAT, "pair", FRAMES)
DETAILS["flattened_ondisk"] = (FLAT, "pair", ROOT / "data/attempt_clf/clips_crop")   # restricted to FRAMES clips
FROZEN = ROOT / "research/attempt_clf/flattened_frozen_fights.txt"


def extract_frames():
    import attempt_clf as ac
    import cv2
    import open_clip
    import torch
    from PIL import Image
    model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    FRAMES.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in load_rows().values():
        by.setdefault(r["video_url"], []).append((float(r["video_time_start"]) - 2.0, float(r["video_time_end"]) + 1.0))
    for name, wins in sorted(by.items()):
        path, out = ac.clip_path(name), FRAMES / f"{name}.npz"
        if not path.exists() or out.exists():
            continue
        cap, ims, ts = cv2.VideoCapture(str(path)), [], []
        for w0, w1 in sorted(wins):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, w0 - 1.0) * 1000)
            nxt = w0
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > w1:
                    break
                if t < nxt:
                    continue
                nxt = t + 0.5
                _, f = cap.retrieve()
                ims.append(prep(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))); ts.append(t)
        cap.release()
        X, Xm = [], []
        with torch.no_grad():
            for k in range(0, len(ims), 32):
                b = torch.stack(ims[k:k + 32])
                for o, x in ((X, b), (Xm, torch.flip(b, dims=[3]))):
                    e = model.encode_image(x).float()
                    o.append((e / e.norm(dim=-1, keepdim=True)).numpy())
        np.savez_compressed(out, X=np.concatenate(X), Xm=np.concatenate(Xm), t=np.array(ts))
        print(f"{name}: {len(ts)} frames", flush=True)


def load_rows():
    return {"|".join([r["fight_id"], r["round"], r["video_url"], r["video_time_start"]]): r
            for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8"))
            if "excluded_" not in r["notes"] and r["sub_type"] == "rnc"}


def from_crops(rows, folder):
    X, Xm, key, el, how = [], [], [], [], []
    for d in sorted(p for p in folder.iterdir() if (p / "index.csv").exists()):
        idx = list(csv.DictReader(open(d / "index.csv", encoding="utf-8")))
        if not idx:
            continue
        a, b = fn.features(d)
        for n, r in enumerate(idx):
            if r["row_key"] in rows:
                X.append(a[n]); Xm.append(b[n]); key.append(r["row_key"]); how.append(r.get("how", ""))
                el.append(float(r["t"]) - float(rows[r["row_key"]]["video_time_start"]))
    return X, Xm, key, el, how


def from_pair(rows, folder, only=None):
    """Cached fighter-crop features at 2 fps; frames from attempt start - 2 s to end + 1 s (the crop windows).
    only: clip names to keep (None = all)."""
    by = {}
    for k, r in rows.items():
        by.setdefault(r["video_url"], []).append(k)
    X, Xm, key, el = [], [], [], []
    for name, ks in sorted(by.items()):
        f = folder / f"{name}.npz"
        if not f.exists() or (only is not None and name not in only):
            continue
        d = np.load(f)
        dm = d["Xm"] if "Xm" in d.files else d["X"]   # older caches (21 clips) have no mirrored features
        for n, t in enumerate(d["t"]):
            for k in ks:
                s, e = float(rows[k]["video_time_start"]), float(rows[k]["video_time_end"])
                if s - 2.0 <= t <= e + 1.0:
                    X.append(d["X"][n]); Xm.append(dm[n]); key.append(k); el.append(t - s)
                    break
    return X, Xm, key, el, [""] * len(key)


def load(name):
    (k_, pos, neg), kind, folder = DETAILS[name]
    rows = load_rows()
    if kind == "crops":
        X, Xm, key, el, how = from_crops(rows, folder)
    else:
        only = {p.name[:-4] for p in FRAMES.glob("*.npz")} if name == "flattened_ondisk" else None
        X, Xm, key, el, how = from_pair(rows, folder, only)
    X, Xm, key, el, how = map(np.array, (X, Xm, key, el, how))

    def value(row, t):
        v = sm.state_at(row, t).get(k_, "")
        return 1 if v in pos else 0 if v in neg else -1

    y = np.array([value(rows[k], max(0.0, e)) for k, e in zip(key, el)])
    truth = {k: value(rows[k], 2.0) for k in np.unique(key)}
    return rows, X, Xm, key, el, how, y, truth


def test_clips():
    """Clip file names listed in the table of phase3_labels/NEW_TEST_FIGHTS.md (the only clean test fights); rows whose
    Labeled cell starts with "dropped" (no usable video) are left out."""
    import re
    text = (ROOT / "phase3_labels/NEW_TEST_FIGHTS.md").read_text(encoding="utf-8")
    return {m.group(1) for m in re.finditer(r"^\|\s*`([^`]+\.mp4)`\s*\|[^|]*\|[^|]*\|\s*([^|]*)\|", text, flags=re.M)
            if not m.group(2).strip().lower().startswith("dropped")}


def new_fights():
    """Score opponent flattened once on the clean test clips (same recipe as arm_reader.py --new).
    2026-12-08: test = clips listed in NEW_TEST_FIGHTS.md only; training = the frozen fights only (minus any attacker
    who appears in the test). Other labeled fights that are neither (e.g. Oliveira v Chandler 2) are left out. This only
    restricts which fights are used; the recipe is unchanged."""
    rows, X, Xm, key, el, _, y, truth = load("flattened")
    old = set(FROZEN.read_text(encoding="utf-8").split("\n"))
    tests = test_clips()
    new = np.array([rows[k]["video_url"] in tests and rows[k]["fight_id"] not in old for k in key])
    if not new.any():
        print("no test-clip attempts with fighter-crop features"); return
    new_att = {rows[k]["attacker"] for k in key[new]}
    frozen = np.array([rows[k]["fight_id"] in old for k in key])
    tr = frozen & (y >= 0) & (el >= 0) & np.array([rows[k]["attacker"] not in new_att for k in key])
    p = np.full(len(y), np.nan)
    p[new & (y >= 0)] = ar.train_and_score(X, Xm, y, tr, new & (y >= 0))
    f, t, s = ar.attempt_scores(rows, key, el, p, truth)
    if not 0 < t.sum() < len(t):
        text = f"{len(t)} new attempts, all one class: no ranking score."
    else:
        text = ar.report_section("New fights, scored once", ar.score_summary(f, t, s)).replace("under the chin", "flattened")
    (ROOT / "reports/flattened_new_fights.md").write_text(
        f"# Opponent-flattened reader on fights it never saw\n\n{text}\n", encoding="utf-8")
    print(text)


def run(name):
    rows, X, Xm, key, el, how, y, truth = load(name)
    grp = ar.attacker_groups(rows, key)
    f, t, s = ar.cross_validate(rows, X, Xm, key, el, y, truth, grp)
    m = ar.score_summary(f, t, s)
    # crop coverage per class: crops inside seconds 1-4 per attempt, and share of fallback crops (legs only)
    win = (el >= 1.0) & (el <= 4.0)
    cov = {}
    for c in (1, 0):
        ks = [k for k in truth if truth[k] == c]
        n = [int((win & (key == k)).sum()) for k in ks]
        fb = [(how[key == k] == "box").mean() for k in ks if (key == k).any()]
        cov[c] = (len(ks), np.mean(n) if n else 0, np.mean(fb) if fb else 0)
    print(f"== {name}: {m['n']} attempts, {m['fights']} fights, {m['under']} positive")
    print(f"   ROC-AUC {m['auc']:.2f} (95% {m['lo']:.2f} to {m['hi']:.2f})  kappa {m['kappa']:.2f}  "
          f"balanced {m['bal']:.0%}  accuracy {m['acc']:.0%} vs common {m['common']:.0%}")
    for c, lab in ((1, "positive"), (0, "negative")):
        print(f"   {lab}: {cov[c][0]} attempts with crops, {cov[c][1]:.1f} crops in s1-4 on average, "
              f"{cov[c][2]:.0%} fallback crops")
    return m


if __name__ == "__main__":
    if "--extract-frames" in sys.argv:
        extract_frames()
    if "--new" in sys.argv:
        new_fights(); sys.exit()
    if "--freeze" in sys.argv:
        rows, *_, truth = load("flattened")
        fights = sorted({rows[k]["fight_id"] for k in truth if truth[k] >= 0})
        FROZEN.write_text("\n".join(fights), encoding="utf-8")
        print(f"froze {len(fights)} fights, {sum(v >= 0 for v in truth.values())} attempts"); sys.exit()
    for d in ([a for a in sys.argv[1:] if a in DETAILS] or DETAILS):   # an imported module appends --crop to argv
        run(d)
