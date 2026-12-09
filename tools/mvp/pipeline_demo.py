"""Pipeline demo on a NEW fight (issue #14): shows each step on screen, then the calculations.

    python -I tools/mvp/pipeline_demo.py data/clips/demo_new/pantoja_royval_r2.mp4 [--window 2,7] [--out ...]

Needs: data/demo_labels/typed_labels.csv (typed labels of the demo fight; NOT in labels.csv), CLIP features of the clip
(data/attempt_clf/clips_crop/<clip>.npz) so the detector can score it. Output: data/mvp/<clip>_pipeline.mp4, LOCAL ONLY
(broadcast pixels, data/ is git-ignored). Run with the clip venv (needs torch + open_clip).

What is REAL (computed from the video, models trained without this fight):
  1 FIGHTERS    the pose model (rncv_pose_v1, YOLO11m-pose fine-tuned on grappling) finds every person: box + skeleton
  2 REFEREE     the referee test (src/referee.py) crosses out the referee if there is one (nothing to do if not)
  3 ATTEMPT     attempt detector (CLIP on the pair crop + logistic regression): BACK ATTACK DETECTED
  4 NECK CROP   square around the fighters' heads -> arm reader (under chin / over jaw), frozen, same-attacker fights dropped
What is TYPED (not read from video): the attempt window, arm/leg/hand factors, outcome. The finish % and HP bar (step 5) are
the v0.8 model run on those typed labels. Skeletons are only drawn; no later step reads them (the neck crop uses the
head keypoints). The detector's crop is built from the same person boxes but has no referee filter.
"""
import argparse
import csv
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "tools/mvp", "src", "research/model", "research/attempt_clf")]
import detector_live as dl  # noqa: E402
import hud as hudmod  # noqa: E402
from hp_display import hp_shown, on_empty  # noqa: E402  HP stops at 5 until a finish (issue #5)
from demo import OUTCOME_TXT, SUCCESS, state_at  # noqa: E402

W, H, PANEL = 1600, 900, 420
VW, TOP, VH = W - PANEL, 64, 664              # video box
FPS_READ, HISTORY = 4.0, 3.0
REF_THR, SIZE = 0.6, 224
BG, INK, DIM, LINE = (14, 17, 22), (231, 235, 240), (139, 149, 163), (44, 51, 61)
AMBER, ORANGE, BLUE, GREEN, RED = (255, 170, 40), (255, 138, 61), (76, 194, 255), (95, 211, 141), (255, 92, 92)
Fnt = lambda n, s: ImageFont.truetype(f"C:/Windows/Fonts/{n}", s)
T_BIG, T_MID, T_SM, T_TINY = Fnt("bahnschrift.ttf", 54), Fnt("bahnschrift.ttf", 28), Fnt("bahnschrift.ttf", 20), Fnt("bahnschrift.ttf", 15)
LIMIT = "KEY LIMIT: finish % and HP are computed from hand-entered labels, not read from the video"
STAGES = ["1 FIGHTERS", "2 REFEREE", "3 ATTEMPT", "4 NECK + ARM", "5 CALCULATE"]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]      # COCO-17 bones, as in src/pose_smoke.py
KP_THR = 0.3
REF_GREY = (150, 160, 175)


# ---------------- analysis (real, from the video) ----------------
class Eyes:
    """Pose model + CLIP: person boxes, referee flags, pair box, neck square, arm features: everything stages 1-3 draw."""

    def __init__(self):
        import open_clip
        from referee import referee_score
        from yolo_pose_onnx import YoloPoseOnnx
        self.rs = referee_score
        self.det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
        self.clip, _, self.prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.clip.eval()

    def __call__(self, frame, want_feat):
        import torch
        from save_neck_crops import neck_square
        k, s = self.det(frame, nms_thr=0.65, score_thr=0.25)
        b = self.det.last_boxes
        out = {"boxes": [], "pair": None, "neck": None, "feat": None}
        if not len(b):
            return out
        ref = [self.rs(frame, k[j], s[j]) > REF_THR for j in range(len(b))]
        out["boxes"] = [(*map(float, b[j][:4]), bool(ref[j])) for j in range(len(b))]
        top = b[0]                                   # the detector's pair crop (attempt_clf.pair_crop): no referee filter
        keep = [x for x in b if not (x[2] < top[0] or x[0] > top[2] or x[3] < top[1] or x[1] > top[3])]
        x0, y0, x1, y1 = min(x[0] for x in keep), min(x[1] for x in keep), max(x[2] for x in keep), max(x[3] for x in keep)
        w, h = x1 - x0, y1 - y0
        Hh, Ww = frame.shape[:2]
        out["pair"] = (max(0, x0 - .25 * w), max(0, y0 - .25 * h), min(Ww, x1 + .25 * w), min(Hh, y1 + .25 * h))
        fighters = [j for j in range(len(b)) if not ref[j]]
        if not fighters:
            return out
        t0 = b[fighters[0]]
        kp = [j for j in fighters if not (b[j][2] < t0[0] or b[j][0] > t0[2] or b[j][3] < t0[1] or b[j][1] > t0[3])][:2]
        sq = neck_square(k, s, b, kp)
        if sq is None:
            return out
        out["neck"] = tuple(map(float, sq))
        out["fighters"] = kp
        if want_feat:
            cx, cy, half = sq
            a0, b0, a1, b1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(Ww, cx + half)), int(min(Hh, cy + half))
            if a1 - a0 >= 20 and b1 - b0 >= 20:
                img = Image.fromarray(cv2.cvtColor(cv2.resize(frame[b0:b1, a0:a1], (SIZE, SIZE)), cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    e = self.clip.encode_image(torch.stack([self.prep(img), self.prep(img.transpose(Image.FLIP_LEFT_RIGHT))])).float()
                out["feat"] = (e / e.norm(dim=-1, keepdim=True)).numpy()
        return out


def pose_pass(frames, cache):
    """Pose model only (no CLIP): per frame the person boxes, keypoints, scores and referee flags. Every 3rd frame, held in
    between (the same cadence as `analyse`). Cached next to the other demo caches in data/mvp (git-ignored)."""
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    from referee import referee_score
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    out, last = [], {"boxes": [], "kp": [], "sc": [], "ref": []}
    for i, fr in enumerate(frames):
        if i % 3 == 0:
            k, s = det(fr, nms_thr=0.65, score_thr=0.25)
            b = det.last_boxes
            last = {"boxes": [tuple(map(float, x[:4])) for x in b], "kp": [np.asarray(k[j]) for j in range(len(b))],
                    "sc": [np.asarray(s[j]) for j in range(len(b))],
                    "ref": [bool(referee_score(fr, k[j], s[j]) > REF_THR) for j in range(len(b))]}
        out.append(last)
        if i % 100 == 0:
            print("pose", i, flush=True)
    pickle.dump(out, open(cache, "wb"))
    return out


def content_box(clip):
    """(x0, y0, x1, y1) of the picture inside the baked-in black bars some re-uploads have."""
    cap = cv2.VideoCapture(str(clip))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gs = []
    for k in range(40):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k / 40))
        ok, f = cap.read()
        if ok:
            gs.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    g = np.max(gs, axis=0)
    cols, rows_ = np.where(g.max(0) > 25)[0], np.where(g.max(1) > 25)[0]
    return int(cols[0]), int(rows_[0]), int(cols[-1]) + 1, int(rows_[-1]) + 1


def analyse(clip, row):
    cache = ROOT / "data/mvp" / f"{clip.stem}_pipe2.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    import arm_reader as ar
    eyes = Eyes()
    data = ar.load_neck_crops()
    rows_, X, Xm, key, el, y, truth = data
    mine = {row["attacker"]}                         # the arm reader never trains on this attacker's other fights
    tr = (y >= 0) & (el >= 0) & np.array([rows_[k]["attacker"] not in mine for k in key])
    m = ar.LogisticRegression(C=ar.C, max_iter=3000, class_weight="balanced").fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
    cv_rows = np.array([rows_[k]["attacker"] not in mine for k in key])
    _, _, cs = ar.cross_validate(rows_, X[cv_rows], Xm[cv_rows], key[cv_rows], el[cv_rows], y[cv_rows],
                                 {k: v for k, v in truth.items() if rows_[k]["attacker"] not in mine},
                                 ar.attacker_groups(rows_, key[cv_rows]))
    margin = float(np.median(np.abs(cs - 0.5)))
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cx0, cy0, cx1, cy1 = content_box(clip)
    frames, last, nxt, i = [], None, 0.0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = fr[cy0:cy1, cx0:cx1]
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if i % 3 == 0 or last is None:
            read = t >= nxt
            last = eyes(fr, read)
            last["t"] = t
            last["p"] = float(m.predict_proba(last["feat"])[:, 1].mean()) if last["feat"] is not None else None
            last["feat"] = None
            if read:
                nxt = t + 1 / FPS_READ
        frames.append({**last, "t": t})
        i += 1
        if i % 100 == 0:
            print("analysed", i, flush=True)
    res = {"frames": frames, "fps": fps, "margin": margin, "n_train": int(tr.sum())}
    pickle.dump(res, open(cache, "wb"))
    return res


# ---------------- calculation (typed labels -> finish %, HP) ----------------
def calc_timeline(row):
    import model_v07 as m7
    import run_v07_coach as rc
    import state_model as sm
    train = sm.load()
    rc.setup(lean=True); sm.USE_FATIGUE = False
    m7.D0.update(m7.round_d0(sm.load()))
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    cards = list(csv.DictReader(open(ROOT / "research/model/priors_v07.csv", encoding="utf-8")))
    beta, cov = rc.fit_cov(train, cards)
    mult = {f: math.exp(beta[2 + n]) for n, f in enumerate(m7.FEATS)}
    tr = [(tt, c) for tt, c, *_ in sm.consciousness_trace(row, ramp_in=sm.LANDMARK)]
    dur = sm.duration(row)
    out, shown = [], 0.0
    for n in range(int(dur / 0.1) + 1):
        el = n * 0.1
        st = state_at(row, el)
        air = tr[min(len(tr) - 1, n)][1] / 100
        target = sm.predict(beta, m7.x_at(row, el), sample=False)   # the tested model's number, no display rule (#4)
        shown += (target - shown) * 0.35
        out.append((el, shown, air, st))
    secs = []
    for n, (el, _, air, _) in enumerate(out):
        past = out[max(0, n - 10):n + 1]
        rate = (past[0][2] - air) / max(0.2, el - past[0][0]) if len(past) > 5 else 0
        secs.append(None if len(past) <= 5 else 0.0 if air <= 0.01 else air / rate if rate > 0.01 else None)
    return {"tl": out, "secs": secs, "mult": mult, "n_train": len(train), "dur": dur, "peak": max(o[1] for o in out)}


# ---------------- drawing ----------------
def text(d, xy, s, font, fill, anchor=None):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def to_canvas(b, sx, ox, oy):
    return [b[0] * sx + ox, b[1] * sx + oy, b[2] * sx + ox, b[3] * sx + oy]


def dashed(d, box, col, width=3, dash=14):
    x0, y0, x1, y1 = box
    for a, b_ in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(1, int(math.dist(a, b_) // dash))
        for i in range(0, n, 2):
            p, q = i / n, min(1, (i + 1) / n)
            d.line([a[0] + (b_[0] - a[0]) * p, a[1] + (b_[1] - a[1]) * p, a[0] + (b_[0] - a[0]) * q, a[1] + (b_[1] - a[1]) * q], fill=col, width=width)


def ribbon(d, active):
    text(d, (20, 20), "RNCV pipeline", T_SM, DIM)
    x = 200
    for i, name in enumerate(STAGES):
        w = int(d.textlength(name, font=T_SM)) + 34
        on, done = i == active, i < active
        d.rounded_rectangle([x, 12, x + w, 50], 8, fill=AMBER if on else (30, 36, 44), outline=AMBER if (on or done) else LINE, width=2)
        text(d, (x + 17, 21), name, T_SM, BG if on else (INK if done else DIM))
        x += w + 12


def stage_panel(img, ts, ps, now, stage, det_on, p_now, arm_line, arm_word):
    d = ImageDraw.Draw(img)
    x0 = W - PANEL
    d.rectangle([x0, 0, W, H], fill=BG)
    d.line([x0, 0, x0, H], fill=LINE, width=2)
    x, w = x0 + 24, PANEL - 48
    text(d, (x, 16), "RNCV // PIPELINE (real parts)", T_TINY, DIM)
    blurbs = {0: ("1  FIND THE FIGHTERS", "The pose model (YOLO11m-pose,\nfine-tuned on grappling) finds\nevery person and draws a box and\na skeleton: 17 joints each."),
              1: ("2  FIND THE REFEREE", "A skin test checks each person.\nIf one is the referee he is\ncrossed out (grey). If there is no\nreferee in view, nothing to do."),
              2: ("3  FIND THE ATTEMPT", "CLIP looks at the crop around the\nfighters, a small model scores\n'back attack' twice a second.\nTrained without this fight."),
              3: ("4  NECK CROP + ARM", "A square around the fighters' heads\nis cut out. The arm reader scores\nit: arm under the chin, or over\nthe jaw. Frozen model.")}
    title, body = blurbs[stage]
    text(d, (x, 46), title, T_MID, AMBER)
    text(d, (x, 90), body, T_SM, INK)
    if stage < 2:
        text(d, (x, H - 150), "Skeletons are only drawn. No later\nstep reads them.", T_TINY, DIM)
        return
    # detector strip + sparkline
    y = 230
    d.rounded_rectangle([x, y, x + w, y + 36], 7, fill=(AMBER + (255,)) if det_on else (30, 36, 44))
    text(d, (x + 12, y + 6), "BACK ATTACK DETECTED" if det_on else "SCANNING", T_SM, BG if det_on else DIM)
    gy0, gy1 = y + 56, y + 190
    d.rectangle([x, gy0, x + w, gy1], outline=LINE)
    for th in (dl.TH_ON, dl.TH_OFF):
        yy = gy1 - (gy1 - gy0) * th
        d.line([x, yy, x + w, yy], fill=(70, 78, 90))
    span = max(ts[-1] - ts[0], 1e-6)
    pts = [(x + w * (t - ts[0]) / span, gy1 - (gy1 - gy0) * min(1, p)) for t, p in zip(ts, ps)]
    d.line(pts, fill=BLUE, width=2)
    cx = x + w * (now - ts[0]) / span
    d.line([cx, gy0, cx, gy1], fill=INK, width=2)
    text(d, (x, gy1 + 6), f"detector score {p_now:.2f}  (on at {dl.TH_ON:.2f}, off at {dl.TH_OFF:.2f})", T_TINY, DIM)
    if stage >= 3:
        y = 480
        text(d, (x, y), "ARM READER", T_TINY, DIM)
        text(d, (x, y + 22), arm_word, T_MID, GREEN if "UNDER" in arm_word else ORANGE if "OVER" in arm_word else DIM)
        text(d, (x, y + 62), arm_line, T_TINY, DIM)
    text(d, (x, H - 150), "The detector itself has no referee\nfilter. Skeletons are only drawn.", T_TINY, DIM)


def tiles(img, frame, an, now, layers):
    """Bottom strip: full frame -> detector crop -> middle square CLIP sees -> neck crop."""
    d = ImageDraw.Draw(img)
    y0, th = TOP + VH + 10, 130
    d.rectangle([0, TOP + VH, VW, H], fill=BG)
    fh, fw = frame.shape[:2]
    def put(x, crop, label, sub, outline=LINE):
        if crop is None or crop.size == 0:
            return x
        s = th / crop.shape[0]
        wv = min(int(crop.shape[1] * s), 240)
        tile = Image.fromarray(cv2.cvtColor(cv2.resize(crop, (wv, th)), cv2.COLOR_BGR2RGB))
        img.paste(tile, (x, y0))
        d.rectangle([x, y0, x + wv, y0 + th], outline=outline, width=2)
        text(d, (x, y0 + th + 2), label, T_TINY, INK)
        text(d, (x, y0 + th + 18), sub, T_TINY, DIM)
        return x + wv + 34
    x = 20
    x = put(x, frame, "full frame", "what the broadcast shows")
    pair = an["pair"]
    if pair and "detect" in layers:
        c = frame[int(pair[1]):int(pair[3]), int(pair[0]):int(pair[2])]
        if c.size:
            d.text((x - 28, y0 + th // 2 - 12), ">", font=T_MID, fill=AMBER)
            x = put(x, c, "detector crop", "union of boxes + 25%")
            ch, cw = c.shape[:2]
            m = min(ch, cw)
            sq = c[(ch - m) // 2:(ch + m) // 2, (cw - m) // 2:(cw + m) // 2]
            d.text((x - 28, y0 + th // 2 - 12), ">", font=T_MID, fill=AMBER)
            x = put(x, sq, "what CLIP sees", "middle square, 224 px", AMBER)
    if an["neck"] and "neck" in layers:
        cx, cy, half = an["neck"]
        a0, b0, a1, b1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(fw, cx + half)), int(min(fh, cy + half))
        d.text((x - 28, y0 + th // 2 - 12), "|", font=T_MID, fill=DIM)
        put(x, frame[b0:b1, a0:a1], "arm reader's neck crop", "fighters' heads, referee dropped", (255, 220, 60))


def video_layer(img, frame, an, sx, ox, oy, layers, pose=None):
    d = ImageDraw.Draw(img, "RGBA")
    if "detect" in layers and "neck" not in layers and an["pair"]:
        dashed(d, to_canvas(an["pair"], sx, ox, oy), (255, 255, 255, 230), 3)
        text(d, (to_canvas(an["pair"], sx, ox, oy)[0] + 6, to_canvas(an["pair"], sx, ox, oy)[1] + 4), "detector crop", T_TINY, (255, 255, 255))
    if "pose" in layers and pose and pose["boxes"]:
        refs = pose["ref"] if "ref" in layers else [False] * len(pose["boxes"])
        n_f = 0
        for b, kp, sc, is_ref in zip(pose["boxes"], pose["kp"], pose["sc"], refs):
            bb = to_canvas(b, sx, ox, oy)
            if "ref" not in layers:                              # step 1: every person alike
                col = (255, 255, 255)
            elif is_ref:
                col = REF_GREY
            else:
                col = (ORANGE, BLUE)[n_f % 2]
                n_f += 1
            a = 255
            for p, q in SKELETON:
                if sc[p] >= KP_THR and sc[q] >= KP_THR:
                    d.line([kp[p][0] * sx + ox, kp[p][1] * sx + oy, kp[q][0] * sx + ox, kp[q][1] * sx + oy], fill=col + (a,), width=4)
            for j in np.where(sc >= KP_THR)[0]:
                cx_, cy_ = kp[j][0] * sx + ox, kp[j][1] * sx + oy
                d.ellipse([cx_ - 4, cy_ - 4, cx_ + 4, cy_ + 4], fill=col + (a,))
            if "ref" not in layers:
                d.rectangle(bb, outline=col + (170,), width=2)
                text(d, (bb[0] + 4, bb[1] + 2), "PERSON", T_TINY, col)
            elif is_ref:
                dashed(d, bb, col + (255,), 3)
                d.line([bb[0], bb[1], bb[2], bb[3]], fill=(255, 92, 92, 255), width=6)        # crossed out
                d.line([bb[0], bb[3], bb[2], bb[1]], fill=(255, 92, 92, 255), width=6)
                text(d, (bb[0] + 4, bb[1] + 2), "REFEREE: crossed out", T_SM, (200, 208, 220))
            else:
                d.rectangle(bb, outline=col + (255,), width=3)
                text(d, (bb[0] + 4, bb[1] + 2), "FIGHTER", T_SM, col)
        if "ref" in layers and not any(refs):
            d.rounded_rectangle([ox + 12, oy + 12, ox + 520, oy + 52], 8, fill=(24, 29, 36, 220))
            text(d, (ox + 24, oy + 18), "no referee in view: nothing to cross out", T_SM, INK)
    if "neck" in layers and an["neck"]:
        cx, cy, half = an["neck"]
        bb = to_canvas((cx - half, cy - half, cx + half, cy + half), sx, ox, oy)
        d.rectangle(bb, outline=(255, 220, 60, 255), width=4)
        text(d, (bb[0] + 4, bb[3] - 26), "neck crop", T_SM, (255, 220, 60))


# ---------------- composition ----------------
class Show:
    def __init__(self, clip, row, A, C, crop, P=None):
        self.clip, self.row, self.A, self.C, self.P = clip, row, A, C, P
        self.off = (crop[0], crop[1])
        dts = np.load(ROOT / "data/mvp" / f"{clip.stem}_det.npz")
        self.ts, self.ps = dts["t"], dts["p"]
        self.ev = []
        cap = cv2.VideoCapture(str(clip))
        cap.release()
        self.vw, self.vh = crop[2] - crop[0], crop[3] - crop[1]
        self.sx = min(VW / self.vw, VH / self.vh)
        self.ox = (VW - int(self.vw * self.sx)) // 2
        self.oy = TOP + (VH - int(self.vh * self.sx)) // 2
        self.start, self.end = float(row["video_time_start"]), float(row["video_time_end"])
        self.hud = hudmod.Panel(W - PANEL, W, H, C["mult"], "v0.8")
        self.gate = dl.Gate(self.ts, self.ps)
        self.reads = [(f["t"], f["p"]) for f in A["frames"] if f["p"] is not None]
        self.lo, self.hi = 0.5 - A["margin"], 0.5 + A["margin"]
        self.on = False

    def shift(self, an):
        """Boxes are in full-frame pixels; the shown picture is cropped to its real content (source has baked-in black bars)."""
        ox, oy = self.off
        cw, ch = self.vw, self.vh
        box = lambda b: (max(0, b[0] - ox), max(0, b[1] - oy), min(cw, b[2] - ox), min(ch, b[3] - oy))
        out = dict(an)
        out["boxes"] = [(*box(b), b[4]) for b in an["boxes"]]
        out["pair"] = box(an["pair"]) if an["pair"] else None
        out["neck"] = (an["neck"][0] - ox, an["neck"][1] - oy, an["neck"][2]) if an["neck"] else None
        return out

    def arm(self, now):
        recent = [p for t, p in self.reads if now - HISTORY <= t <= now]
        if not recent:
            return "can't see the heads", "no readable neck crop"
        p = float(np.mean(recent))
        word = "UNDER CHIN" if p >= self.hi else "OVER JAW" if p <= self.lo else "not sure"
        return word, f"score {p:.2f}   (calls only above {self.hi:.2f} / below {self.lo:.2f}; not a probability)"

    def compose(self, frame, i, now, layers, stage, footer, tag=None):
        an = self.shift(self.A["frames"][min(i, len(self.A["frames"]) - 1)])
        canvas = np.zeros((H, W, 3), np.uint8); canvas[:] = BG[::-1]
        small = cv2.resize(frame, (int(self.vw * self.sx), int(self.vh * self.sx)))
        canvas[self.oy:self.oy + small.shape[0], self.ox:self.ox + small.shape[1]] = small
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pose = self.P[min(i, len(self.P) - 1)] if self.P else None
        video_layer(img, frame, an, self.sx, self.ox, self.oy, layers, pose)
        tiles(img, frame, an, now, layers)
        det_on, p_now = self.gate(now)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, VW, TOP - 2], fill=BG)
        ribbon(d, stage)
        word, line = self.arm(now) if "neck" in layers else ("", "")
        if "calc" in layers:
            el = max(0.0, now - self.start)
            k = min(len(self.C["tl"]) - 1, int(el / 0.1))
            _, fin, air, st = self.C["tl"][k]
            live = self.start - 0.5 <= now <= self.end
            ended = now > self.end
            end = None
            if ended:
                o = self.row["outcome"]
                end = (OUTCOME_TXT.get(o, o.upper()), self.end - self.start, self.C["peak"], o in SUCCESS)
            finished = ended and self.row["outcome"] in SUCCESS
            hp = 0.0 if finished else hp_shown(air) if (live or ended) else 1.0      # 0 only at a finish
            self.hud.draw(img, now, self.row["attacker"], self.row["defender"], fin if (live or ended) else 0, hp,
                          0.0 if ended and self.row["outcome"] in SUCCESS else self.C["secs"][k] if live else None, st if (live or ended) else {},
                          live or ended, (det_on, p_now), end, empty=live and on_empty(air))
            d = ImageDraw.Draw(img)
            text(d, (VW + 24, 700), "ARM READER (real)", T_TINY, DIM)
            text(d, (VW + 24, 722), word, T_MID, GREEN if "UNDER" in word else ORANGE if "OVER" in word else DIM)
            text(d, (VW + 24, 758), line[:48], T_TINY, DIM)
            text(d, (VW + 24, 780), "typed: " + ", ".join(f"{k_}={v}" for k_, v in st.items() if v and k_ in ("choke_arm_position", "control", "defender_two_on_one"))[:60], T_TINY, DIM)
        else:
            stage_panel(img, self.ts, self.ps, now, stage, det_on, p_now, line, word)
        d = ImageDraw.Draw(img)
        warn = footer == LIMIT
        d.rectangle([0, H - 34, W, H], fill=(70, 38, 10) if warn else (24, 29, 36))
        text(d, (20, H - 28), footer, T_SM, AMBER if warn else INK)
        if tag:
            d.rounded_rectangle([VW - 190, TOP + 10, VW - 14, TOP + 52], 8, fill=(255, 92, 92))
            text(d, (VW - 178, TOP + 16), tag, T_SM, BG)
        return np.asarray(img)[:, :, ::-1].copy()


def card(lines, fps, secs, big=None, accent=AMBER):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = 90
    for s, font, col in lines:
        for part in s.split("\n"):
            text(d, (90, y), part, font, col)
            y += int(font.size * 1.5)
        y += 14
    frame = np.asarray(img)[:, :, ::-1].copy()
    return [frame] * int(fps * secs)


def render(clip, window, out):
    lab = [r for r in csv.DictReader(open(ROOT / "data/demo_labels/typed_labels.csv", encoding="utf-8")) if r["video_url"] == clip.name]
    if not lab:
        raise SystemExit(f"no typed label for {clip.name}")
    row = lab[0]
    t, p = dl.scores(clip.name, row["fight_id"])               # detector trained on every labeled fight; this one is new
    A = analyse(clip, row)
    C = calc_timeline(row)
    fps = A["fps"]
    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    crop = content_box(clip)
    print("content box", crop, "of", frames[0].shape[1], "x", frames[0].shape[0])
    frames = [f[crop[1]:crop[3], crop[0]:crop[2]] for f in frames]
    crop = (0, 0, crop[2] - crop[0], crop[3] - crop[1])          # analysis was run on the cropped picture
    P = pose_pass(frames, ROOT / "data/mvp" / f"{clip.stem}_pose.pkl")
    S = Show(clip, row, A, C, crop, P)
    tt = [f["t"] for f in A["frames"]]
    idx = lambda s: int(np.searchsorted(tt, s))
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    emit = lambda f: wr.write(f)
    fight = f"{row['attacker']} vs {row['defender']}"
    for f in card([("RNCV: how the pipeline reads a choke", T_BIG, INK), (f"{fight}, round {row['round']}", T_MID, AMBER),
                   ("A fight that is NOT in my labels. The models never trained on it.", T_SM, DIM),
                   ("1  FIND the two fighters (pose model, skeletons)\n2  find the REFEREE, cross him out if he's there\n3  FIND the attempt: back attack detected\n4  CROP the neck and read the arm\n5  CALCULATE finish % and the HP bar", T_MID, INK),
                   ("The calculation (step 5) is not read from video: it runs on hand-entered labels.\nShown as a pipeline, not as a result: weak parts included.", T_SM, AMBER)], fps, 7):
        emit(f)
    w0, w1 = window
    for stage, layers, cap_text in ((0, {"pose"}, "step 1: the pose model finds every person: box and 17-joint skeleton (real)"),
                                    (1, {"pose", "ref"}, "step 2: a skin test finds the referee, if there is one, and crosses him out (real)"),
                                    (2, {"pose", "ref", "detect"}, "step 3: the detector scores the fighter crop for a back attack (real, trained without this fight)"),
                                    (3, {"pose", "ref", "detect", "neck"}, "step 4: neck crop -> arm reader (real, weak model: kappa 0.37 in tests)")):
        S.gate = dl.Gate(S.ts, S.ps)
        for i in range(idx(w0), idx(w1)):
            emit(S.compose(frames[i], i, tt[i], layers, stage, cap_text))
    S.gate = dl.Gate(S.ts, S.ps)
    S.hud = hudmod.Panel(W - PANEL, W, H, C["mult"], "v0.8")
    slow_lo = S.end - 7.0
    prev = None
    for i in range(0, len(frames)):
        now = tt[i]
        img = S.compose(frames[i], i, now, {"pose", "ref", "detect", "neck", "calc"}, 4, LIMIT, "SLOW-MO 1/3x" if now >= slow_lo and now <= S.end + 3 else None)
        if slow_lo <= now <= S.end + 3 and prev is not None:
            for k in range(1, 3):
                emit(cv2.addWeighted(prev, 1 - k / 3, img, k / 3, 0))
        emit(img)
        prev = img
    # end card from what the run found
    inside = [(a, b) for a, b in [(float(x), float(y)) for x, y in zip(S.ts[:-1], S.ts[1:])]]
    on_frames = float(np.mean([S.ps[k] >= dl.TH_ON for k in range(len(S.ps)) if S.start <= S.ts[k] <= S.end])) if len(S.ps) else 0
    arm_all = [pp for tm, pp in S.reads if S.start <= tm <= S.end]
    arm_mean = float(np.mean(arm_all)) if arm_all else float("nan")
    for f in card([("What was real, what was typed", T_BIG, INK),
                   (f"REAL: the detector scored {100 * on_frames:.0f}% of the typed attempt as 'back attack' (peak {S.ps.max():.2f}).", T_SM, GREEN),
                   (f"REAL: the arm reader's mean score over the attempt was {arm_mean:.2f} (above {S.hi:.2f} = under chin, below {S.lo:.2f} = over jaw).", T_SM, GREEN),
                   (f"HAND-ENTERED: attempt window {S.start:.0f}-{S.end:.0f} s, outcome {row['outcome']}, arm/legs/hands. Finish % peaked at {100 * C['peak']:.0f}%, from those labels.", T_SM, AMBER),
                   ("Known limits: the detector finds back control, not the choke itself; it can't tell you when it will end.\nThe arm reader is below its own quality bar (kappa 0.37 vs 0.4).\nHP and finish % never look at the video.", T_SM, DIM),
                   ("The hand-entered labels for this demo are a first pass and not yet reviewed.", T_SM, AMBER)], fps, 9):
        emit(f)
    wr.release()
    print("wrote", out, f"| {len(frames)} source frames | detector on {100 * on_frames:.0f}% of the typed attempt | arm mean {arm_mean:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--window", default="2,7", help="seconds of the clip replayed for steps 1-4")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    clip = Path(a.clip)
    out = Path(a.out) if a.out else ROOT / "data/mvp" / f"{clip.stem}_pipeline.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    render(clip, tuple(float(x) for x in a.window.split(",")), out)
