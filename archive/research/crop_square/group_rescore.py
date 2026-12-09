"""Next detector version, step 1: the same detector with the 'group of touching people' fighter crop.
(Follow-up to issue #15; group_crop_check.py has the rule and the by-eye check.)

Only the crop changes: same frames, same CLIP model, same middle-square preparation, same detector (+context,
logistic regression C 0.5, leave-one-fight-out). Frames whose group crop equals the old crop reuse the cached
features (identical by construction); only changed frames are re-encoded.

Test fights of the clean new-fight test (phase3_labels/NEW_TEST_FIGHTS.md) are never extracted or trained on here:
the one-run test (research/attempt_clf/newfight_test.py --run-once) has not happened yet.

    python -I archive/research/crop_square/group_rescore.py extract [clip ...]   # resumable, per clip
    python -I archive/research/crop_square/group_rescore.py score              # writes GROUP_RESCORE.md here

Features: data/crop_group/<clip>.npz (git-ignored).
"""
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import referee_crop_check as rc  # noqa: E402  (sets up the repo paths)
import group_crop_check as gc  # noqa: E402
import crop_loss_check as cl  # noqa: E402
import crop_variants as cv  # noqa: E402
import attempt_clf as ac  # noqa: E402

ROOT = rc.ROOT
OUT = ROOT / "data/crop_group"
REPORT = HERE / "GROUP_RESCORE.md"


def test_clips():
    txt = (ROOT / "phase3_labels/NEW_TEST_FIGHTS.md").read_text(encoding="utf-8")
    return set(re.findall(r"^\| `([^`]+)` \|", txt, re.M))


def extract(only):
    import open_clip
    import torch
    from PIL import Image
    from yolo_pose_onnx import YoloPoseOnnx
    model, _, prep = open_clip.create_model_and_transforms(ac.ARCH, pretrained=ac.WEIGHTS)
    model.eval()
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    d = np.load(ROOT / "data/attempt_clf/feats_crop.npz")
    names = list(d["names"])
    clips = ac.clips_and_windows()
    test = test_clips()
    OUT.mkdir(parents=True, exist_ok=True)

    def enc(imgs):
        with torch.no_grad():
            x = torch.stack([prep(Image.fromarray(cv2.cvtColor(g, cv2.COLOR_BGR2RGB))) for g in imgs])
            e = model.encode_image(x).float()
            return (e / e.norm(dim=-1, keepdim=True)).numpy()

    todo = [n for n in sorted(clips) if n in names and n not in test and ac.clip_path(n).exists()
            and (not only or n in only) and not (OUT / f"{n}.npz").exists()]
    for name in todo:
        t0 = time.time()
        m = d["clip"] == names.index(name)
        cached = {round(float(t), 3): x for t, x in zip(d["t"][m], d["X"][m])}
        ts, X, changed, how, batch, slots = [], [], [], [], [], []
        cap = cv2.VideoCapture(str(ac.clip_path(name)))
        step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / ac.SAMPLE_FPS)))
        i = 0
        for lo, hi in ac.spans_to_extract(clips[name]):          # same frame walk as attempt_clf._extract_new
            if lo > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
            while True:
                ok = cap.grab()
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > hi:
                    break
                key = round(t, 3)
                if i % step == 0 and t >= lo and key in cached:
                    _, f = cap.retrieve()
                    kps, sc = det(f, nms_thr=0.65, score_thr=0.25)
                    boxes = det.last_boxes
                    ts.append(key); X.append(cached.pop(key))
                    idx, h = gc.group_rule(f, kps, sc, boxes) if len(boxes) else ([], "none")
                    pile = cl.pile(boxes)
                    diff = bool(idx) and sorted(idx) != sorted(pile)
                    changed.append(diff); how.append(h)
                    if diff:
                        x0, y0, x1, y1 = rc.union_crop(f, [boxes[j] for j in idx])
                        batch.append(f[y0:y1, x0:x1]); slots.append(len(X) - 1)
                        if len(batch) == 32:
                            for s, e in zip(slots, enc(batch)):
                                X[s] = e
                            batch, slots = [], []
                i += 1
        if batch:
            for s, e in zip(slots, enc(batch)):
                X[s] = e
        cap.release()
        np.savez_compressed(OUT / f"{name}.npz", t=np.array(ts), X=np.array(X, np.float32),
                            changed=np.array(changed), how=np.array(how))
        print(f"{name}: {len(ts)} frames, {int(np.sum(changed))} with a new crop, {len(cached)} not matched, "
              f"{time.time() - t0:.0f} s", flush=True)


def score():
    import detector_v2 as d2
    from sklearn.metrics import average_precision_score, roc_auc_score
    X, y, fight, clip, t = d2.load_features("_crop")
    names = np.load(ROOT / "data/attempt_clf/feats_crop.npz")["names"]
    keep, Xg, chg = np.zeros(len(y), bool), np.zeros_like(X), np.zeros(len(y), bool)
    for ci, n in enumerate(names):
        f = OUT / f"{n}.npz"
        if not f.exists():
            continue
        c = np.load(f)
        pos = {tt: j for j, tt in enumerate(c["t"])}
        for r in np.where(clip == ci)[0]:
            j = pos.get(round(float(t[r]), 3))
            if j is not None:
                keep[r], Xg[r], chg[r] = True, c["X"][j], c["changed"][j]
    y, fight, clip, chg = y[keep], fight[keep], clip[keep], chg[keep]
    sets = {"current crop (frozen detector)": X[keep], "group-of-touching-people crop": Xg[keep]}
    ps = {k: d2.leave_one_fight_out_scores(d2.add_context(v, clip), y, fight) for k, v in sets.items()}
    ok = np.all([~np.isnan(p) for p in ps.values()], axis=0)
    ps = {k: p[ok] for k, p in ps.items()}
    y, fight, chg = y[ok], fight[ok], chg[ok]
    boot = cv.paired_bootstrap(ps, y, fight)
    base = list(ps)[0]
    lines = ["# Next detector version: group-of-touching-people crop (follow-up to issue #15)", "",
             f"Generated by `archive/research/crop_square/group_rescore.py score`. {len(np.unique(fight))} fights with video "
             f"(clean new-fight test fights excluded), {len(y):,} frames (base rate {y.mean():.3f}). The crop changed in "
             f"{chg.mean():.1%} of frames ({chg[y == 1].mean():.1%} of attempt frames). Same detector otherwise (+context, "
             f"logistic regression C 0.5, leave-one-fight-out). 95% ranges: {cv.N_BOOT} draws of whole fights (seed "
             f"{cv.SEED}), the same draws for both, so the difference is paired.", "",
             "| Crop | Frame ROC-AUC | 95% range | PR-AUC | Difference vs current | 95% range of difference |",
             "|---|---|---|---|---|---|"]
    for k, p in ps.items():
        a, b = boot[k], boot[k] - boot[base]
        diff = ("- | -" if k == base else
                f"{roc_auc_score(y, p) - roc_auc_score(y, ps[base]):+.3f} | {np.percentile(b, 2.5):+.3f} to {np.percentile(b, 97.5):+.3f}")
        lines.append(f"| {k} | {roc_auc_score(y, p):.3f} | {np.percentile(a, 2.5):.3f} to {np.percentile(a, 97.5):.3f} | "
                     f"{average_precision_score(y, p):.3f} | {diff} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["extract"]:
        extract(set(sys.argv[2:]))
    elif sys.argv[1:2] == ["score"]:
        score()
    else:
        print(__doc__)
