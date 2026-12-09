"""Label-free, Apple-style walk through the pipeline on ONE fight (issue #14).

    "%USERPROFILE%\\.venvs\\clip\\Scripts\\python.exe" -I tools/mvp/blind_demo.py data/clips/demos/oliveira_gamrot.mp4.webm
    ... --stage analyse        # only the slow analysis (cached in data/mvp/<clip>_blind.pkl)
    ... --trial 36 42          # render only that window with every panel (data/mvp/<clip>_blind_trial.mp4)
    ... --stills 5,20,39       # still frames with every panel, plus the detector's CLIP square (data/mvp/stills/)

Everything drawn is computed from the pixels alone: person boxes + joints (YOLO11m-pose, fine-tuned), referee filter,
neck crop, arm reader, back-attack detector (and the middle square its CLIP model actually sees), choke-on light.
No typed label, no finish %, no HP bar. The detector, the arm reader and the light were trained without this fight
(the arm reader and the light also without the same attacker's other fights). The light is the leave-out retrain made
by research/attempt_clf/light_demo_fight.py (frozen recipe and cutoffs); the frozen light itself trained on some demo fights.
Labels are used only for the model splits and where the short slow-motion sits. Nothing from them is shown.
Output: data/mvp/<clip>_blind.mp4 (1920x1080). LOCAL ONLY: broadcast pixels, data/ is git-ignored.
"""
import argparse
import csv
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "tools/mvp", "src", "research/model", "research/attempt_clf")]
import detector_live as dl  # noqa: E402

W, H = 1920, 1080
FPS_READ, HISTORY, REF_THR, SIZE = 4.0, 3.0, 0.6, 224
SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
WHITE, GREY, AMBER, GREEN, ORANGE = (255, 255, 255), (150, 158, 170), (255, 190, 60), (110, 220, 150), (255, 140, 70)
SOFT_GREEN, SKY, GOLD = (150, 215, 170), (130, 195, 255), (214, 150, 0)
LIGHT_RANGE = (-4.0, 4.0)          # the light's score is a log-odds number; its strip shows this range (fill -7.5 is a gap)

# Per-clip moments (seconds on the video clock, as in labels.csv) for each step. Pick them from the analysis: people in frame, a referee, a neck crop.
DEMOS = {
    "pantoja_asakura_r2_b.mp4": dict(
        title=[("Alexandre Pantoja VS Kai Asakura", "name"), ("UFC 310, 8 Dec 2024", "sub"), ("Flyweight title fight", "sub")],
        open=(15.2, 18.0), boxes=(13.8, 15.7), ref=(13.8, 15.7), neck=(26.2, 29.0), arm=(26.2, 31.2), clipsq=(13.8, 17.0), light=(30.0, 36.0), full=8.0),
    "oliveira_gamrot.mp4.webm": dict(
        open=(10.2, 12.5), boxes=(10.2, 12.5), ref=(37.0, 39.0), neck=(35.0, 39.0), arm=(41.0, 46.0), clipsq=(22.0, 26.0), light=(36.0, 42.0), full=27.0, stop=61.75),   # stop: after he rolls off, before the cage climb
}
fnt = lambda n, s: ImageFont.truetype(f"C:/Windows/Fonts/{n}", s)
F = {"h": fnt("GARA.TTF", 100), "s": fnt("GARA.TTF", 40), "t": fnt("GARA.TTF", 32), "tb": fnt("GARABD.TTF", 32),
     "w": fnt("segoeuil.ttf", 66), "m": fnt("GARA.TTF", 34), "xs": fnt("segoeui.ttf", 22)}
CARD = {"big": ("GARA.TTF", 200), "mid": ("GARA.TTF", 140), "bold": ("GARABD.TTF", 150), "name": ("GARABD.TTF", 118), "sub": ("GARA.TTF", 66), "tiny": ("GARA.TTF", 80)}
CF = {k: fnt(n, z) for k, (n, z) in CARD.items()}
INK, MUTED = (16, 16, 18), (110, 110, 118)


# ---------------- analysis: pixels only ----------------
def analyse(clip, attacker):
    cache = ROOT / "data/mvp" / f"{clip.stem}_blind.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    import open_clip
    import torch
    import arm_reader as ar
    from referee import referee_score
    from save_neck_crops import neck_square
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    clipm, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clipm.eval()
    rows_, X, Xm, key, el, y, truth = ar.load_neck_crops()
    other = np.array([rows_[k]["attacker"] != attacker for k in key])      # never the same attacker's fights
    tr = (y >= 0) & (el >= 0) & other
    m = ar.LogisticRegression(C=ar.C, max_iter=3000, class_weight="balanced").fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
    _, _, cs = ar.cross_validate(rows_, X[other], Xm[other], key[other], el[other], y[other],
                                 {k: v for k, v in truth.items() if rows_[k]["attacker"] != attacker}, ar.attacker_groups(rows_, key[other]))
    margin = float(np.median(np.abs(cs - 0.5)))
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i, nxt = [], 0, 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % 2 == 0:
            t = i / fps
            k, s = det(fr, nms_thr=0.65, score_thr=0.25)
            b = det.last_boxes
            rec = {"t": t, "boxes": [], "kp": [], "ks": [], "ref": [], "neck": None, "fighters": [], "p": None}
            if len(b):
                ref = [referee_score(fr, k[j], s[j]) > REF_THR for j in range(len(b))]
                rec.update(boxes=[tuple(map(float, b[j][:4])) for j in range(len(b))], kp=[k[j].copy() for j in range(len(b))],
                           ks=[s[j].copy() for j in range(len(b))], ref=[bool(r) for r in ref])
                fighters = [j for j in range(len(b)) if not ref[j]]
                if fighters:
                    t0 = b[fighters[0]]
                    keep = [j for j in fighters if not (b[j][2] < t0[0] or b[j][0] > t0[2] or b[j][3] < t0[1] or b[j][1] > t0[3])][:2]
                    sq = neck_square(k, s, b, keep)
                    if sq is not None:
                        rec["neck"], rec["fighters"] = tuple(map(float, sq)), keep
                        if t >= nxt:
                            nxt = t + 1 / FPS_READ
                            cx, cy, half = sq
                            a0, b0, a1, b1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
                            if a1 - a0 >= 20 and b1 - b0 >= 20:
                                img = Image.fromarray(cv2.cvtColor(cv2.resize(fr[b0:b1, a0:a1], (SIZE, SIZE)), cv2.COLOR_BGR2RGB))
                                with torch.no_grad():
                                    e = clipm.encode_image(torch.stack([prep(img), prep(img.transpose(Image.FLIP_LEFT_RIGHT))])).float()
                                f = (e / e.norm(dim=-1, keepdim=True)).numpy()
                                rec["p"] = float(m.predict_proba(f)[:, 1].mean())
            frames.append(rec)
        i += 1
        if i % 100 == 0:
            print("analysed", i, flush=True)
    res = {"frames": frames, "fps": fps, "margin": margin, "n_train": int(tr.sum())}
    pickle.dump(res, open(cache, "wb"))
    return res


# ---------------- drawing ----------------
def brackets(d, b, col, w=5, label=None, a=255):
    x0, y0, x1, y1 = b
    L = max(26, 0.16 * min(x1 - x0, y1 - y0))
    c = col + (a,)
    for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([x, y + dy * L, x, y, x + dx * L, y], fill=c, width=w, joint="curve")
    d.rectangle(b, outline=col + (60,), width=1)
    if label:
        d.text((x0 + 2, y0 - 38), label, font=F["t"], fill=c)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def skeleton(d, kp, ks, col):
    for a, b in SKEL:
        if ks[a] > 0.3 and ks[b] > 0.3:
            d.line([tuple(kp[a]), tuple(kp[b])], fill=col + (210,), width=3)
    for j in range(17):
        if ks[j] > 0.3:
            x, y = kp[j]
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=col + (255,))


def text_layer(draw_fn, alpha):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(lay))
    if alpha < 1:
        lay.putalpha(lay.getchannel("A").point(lambda v: int(v * alpha)))
    return lay


def load_light(clip_name):
    """The leave-out choke-on light for this clip (never the frozen one, which trained on some demo fights)."""
    import light_demo_fight as ldf
    f = ldf.DEMO / f"{clip_name}_leaveout.npz"
    if not f.exists():
        raise SystemExit(f"no leave-out light for {clip_name}: run research/attempt_clf/light_demo_fight.py {clip_name} first")
    fid, drop, keep = ldf.leaveout_fights(clip_name)
    assert fid not in keep and not (drop & keep), "the demo light must never have trained on this fight or this attacker"
    z = np.load(f)
    if "train_fights" in z.files:
        trained = set(map(str, z["train_fights"]))
        assert fid not in trained and not (drop & trained), f"{f.name} trained on this fight or this attacker"
    note = json.load(open(ldf.clf.FREEZE))
    return dict(t=z["t"].astype(float), s=z["score"].astype(float), lit=z["lit"].astype(bool), filled=z["filled"].astype(bool),
                on=float(note["cutoff_on"]), off=float(note["cutoff_off"]), n_train=len(keep))


def det_crop(boxes, pad=0.25):
    """The detector's fighter crop, same rule as attempt_clf.pair_crop: ALL person boxes (no referee filter) that
    overlap the top-scoring box, padded 25%; the whole frame when nobody is found."""
    if not boxes:
        return 0, 0, W, H
    top = boxes[0]
    keep = [x for x in boxes if not (x[2] < top[0] or x[0] > top[2] or x[3] < top[1] or x[1] > top[3])]
    x0, y0 = min(x[0] for x in keep), min(x[1] for x in keep)
    x1, y1 = max(x[2] for x in keep), max(x[3] for x in keep)
    w, h = x1 - x0, y1 - y0
    x0, y0 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h))
    x1, y1 = int(min(W, x1 + pad * w)), int(min(H, y1 + pad * h))
    return (x0, y0, x1, y1) if x1 > x0 + 10 and y1 > y0 + 10 else (0, 0, W, H)


def clip_square(c):
    """CLIP's preprocessing (resize short side to 224, then centre-crop 224x224) keeps only the middle square."""
    x0, y0, x1, y1 = c
    s = min(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(cx - s / 2)) + s, int(round(cy - s / 2)) + s


def fit_font(d, txt, key, max_w):
    """The card font, shrunk until the line fits."""
    name, size = CARD[key]
    f = CF[key]
    while d.textlength(txt, font=f) > max_w and size > 30:
        size -= 4
        f = fnt(name, size)
    return f


class Show:
    def __init__(self, clip, A):
        self.clip, self.A = clip, A
        self.cap = cv2.VideoCapture(str(clip))
        self.fps = A["fps"]
        self.cap.grab()                     # some webm clips start their clock late (Oliveira v Gamrot: 9.92 s). Labels, the
        self.t0 = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0   # detector and the light use that clock; frames count from 0
        self.ts, self.ps = dl.scores(clip.name, FIGHT_ID)
        self.lo, self.hi = 0.5 - A["margin"], 0.5 + A["margin"]
        self.reads = [(f["t"], f["p"]) for f in A["frames"] if f["p"] is not None]
        self.gate = dl.Gate(self.ts, self.ps)
        self.light = load_light(clip.name)
        self.writer = None

    def light_at(self, now):
        L = self.light
        k = int(np.searchsorted(L["t"], now, side="right")) - 1        # last second at or before now: never peeks ahead
        if k < 0 or L["filled"][k]:
            return "NO VIEW", None
        return ("CHOKE LIKELY" if L["lit"][k] else "NO"), float(L["s"][k])

    def rec(self, i):
        return self.A["frames"][min(i // 2, len(self.A["frames"]) - 1)]

    def frame_at(self, i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        return self.cap.read()[1]

    def arm(self, now):
        recent = [p for t, p in self.reads if now - HISTORY <= t <= now]
        if not recent:
            return None, "can't see the heads"
        p = float(np.mean(recent))
        return p, "UNDER CHIN" if p >= self.hi else "OVER JAW" if p <= self.lo else "NOT SURE"

    # layers: boxes, skel, ref, neck, pip, arm, det, clipsq (detector crop + CLIP's square + its view), light
    def layered(self, fr, i, layers, tag=None, reset_gate=False):
        now = i / self.fps                  # frame clock (the pose analysis and arm reads)
        tv = now + self.t0                  # video clock (detector, light)
        rec = self.rec(i)
        img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        n_f = 0
        drawn_ref = []
        for j, b in enumerate(rec["boxes"]):
            is_ref = rec["ref"][j]
            if "ref" in layers and is_ref:
                if not any(iou(b, o) > 0.5 for o in drawn_ref):
                    brackets(d, b, (200, 206, 216), 5, "Referee: removed")
                    drawn_ref.append(b)
                continue
            if "skel" in layers:
                skeleton(d, rec["kp"][j], rec["ks"][j], WHITE)
            if "boxes" in layers:
                if "ref" in layers:
                    brackets(d, b, WHITE if n_f == 0 else AMBER, 5, "Fighter")
                    n_f += 1
                else:
                    brackets(d, b, WHITE, 5, "Person")
        if "clipsq" in layers:
            c = det_crop(rec["boxes"])
            q = clip_square(c)
            shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sd = ImageDraw.Draw(shade)
            sd.rectangle(c, fill=(0, 0, 0, 120))
            sd.rectangle(q, fill=(0, 0, 0, 0))
            img.alpha_composite(shade)
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle(c, outline=GREY + (230,), width=2)
            d.text((c[0] + 10, c[1] + 8), "Fighter crop (people + 25%)", font=F["xs"], fill=GREY + (255,))
            brackets(d, q, SKY, 6, "What the detector's CLIP sees")
            a0, b0, a1, b1 = max(0, q[0]), max(0, q[1]), min(W, q[2]), min(H, q[3])
            if a1 - a0 > 10 and b1 - b0 > 10:
                s = 560
                small = cv2.resize(fr[b0:b1, a0:a1], (224, 224), interpolation=cv2.INTER_AREA)       # CLIP's input size
                pip = Image.fromarray(cv2.cvtColor(cv2.resize(small, (s, s), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB))
                x, y = 70, 90
                d.rounded_rectangle([x - 16, y - 16, x + s + 16, y + s + 66], 22, fill=(0, 0, 0, 190))
                img.paste(pip, (x, y))
                d.rectangle([x, y, x + s, y + s], outline=SKY + (255,), width=3)
                d.text((x, y + s + 14), "What CLIP sees (224 x 224)", font=F["t"], fill=WHITE + (255,))
        if "neck" in layers and rec["neck"]:
            cx, cy, half = rec["neck"]
            brackets(d, (cx - half, cy - half, cx + half, cy + half), AMBER, 6, "Neck crop")
            if "pip" in layers:
                a0, b0, a1, b1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
                if a1 - a0 > 10 and b1 - b0 > 10:
                    s = 380
                    pip = Image.fromarray(cv2.cvtColor(cv2.resize(fr[b0:b1, a0:a1], (s, s), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
                    x, y = W - s - 70, 70
                    d.rounded_rectangle([x - 16, y - 16, x + s + 16, y + s + 66], 22, fill=(0, 0, 0, 190))
                    img.paste(pip, (x, y))
                    d.rectangle([x, y, x + s, y + s], outline=AMBER + (255,), width=3)
                    d.text((x, y + s + 14), "What the arm reader sees", font=F["t"], fill=WHITE + (255,))
        if "arm" in layers:
            p, word = self.arm(now) if "neck" in layers or "arm" in layers else (None, "")
            x0, y0, w = W - 470, H - 270, 400
            d.rounded_rectangle([x0 - 24, y0 - 20, x0 + w + 24, y0 + 190], 22, fill=(0, 0, 0, 190))
            d.text((x0, y0), "ARM READER", font=F["xs"], fill=GREY + (255,))
            col = GREEN if word == "UNDER CHIN" else ORANGE if word == "OVER JAW" else GREY
            d.text((x0, y0 + 24), word, font=F["w"], fill=col + (255,))
            by = y0 + 124
            d.line([x0, by, x0 + w, by], fill=(90, 96, 106, 255), width=3)
            d.rectangle([x0 + w * self.lo, by - 9, x0 + w * self.hi, by + 9], fill=(90, 96, 106, 255))
            if p is not None:
                mx = x0 + w * float(np.clip(p, 0, 1))
                d.ellipse([mx - 11, by - 11, mx + 11, by + 11], fill=WHITE + (255,))
            d.text((x0, by + 18), "over jaw", font=F["xs"], fill=GREY + (255,))
            d.text((x0 + w, by + 18), "under chin", font=F["xs"], fill=GREY + (255,), anchor="ra")
            if p is not None:
                d.text((x0 + w / 2, by + 18), f"score {p:.2f}", font=F["xs"], fill=WHITE + (255,), anchor="ma")
        if "det" in layers:
            on, pn = self.gate(tv)
            self.bar_panel(d, 70, H - 270, 400, "BACK ATTACK", "DETECTED" if on else "SCANNING", F["w"], AMBER if on else GREY,
                           dl.TH_OFF, dl.TH_ON, float(np.clip(pn, 0, 1)), "no", "back attack")
        if "light" in layers:
            L = self.light
            word, sc = self.light_at(tv)
            sig = lambda v: 1.0 / (1.0 + np.exp(-v))
            x0, w, y0 = 70, 400, H - 500
            wf, size = F["w"], 66
            while d.textlength(word, font=wf) > w and size > 30:
                size -= 4
                wf = fnt("segoeuil.ttf", size)
            self.bar_panel(d, x0, y0, w, "IS A CHOKE ON?", word, wf, SOFT_GREEN if word == "CHOKE LIKELY" else GREY,
                           float(sig(L["off"])), float(sig(L["on"])), None if sc is None else float(sig(sc)), "no", "choke")
        if tag:
            d.rounded_rectangle([60, 130, 60 + int(d.textlength(tag, font=F["tb"])) + 40, 182], 16, fill=(0, 0, 0, 170))
            d.text((80, 140), tag, font=F["tb"], fill=WHITE + (255,))
        return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def bar_panel(self, d, x0, y0, w, title, word, wf, col, lo, hi, p, lab_lo, lab_hi):
        """Same look as the arm panel: title, big word, bar with a shaded 'not sure' zone, white dot, end labels, score."""
        d.rounded_rectangle([x0 - 24, y0 - 20, x0 + w + 24, y0 + 190], 22, fill=(0, 0, 0, 190))
        d.text((x0, y0), title, font=F["xs"], fill=GREY + (255,))
        d.text((x0, y0 + 24), word, font=wf, fill=col + (255,))
        by = y0 + 124
        d.line([x0, by, x0 + w, by], fill=(90, 96, 106, 255), width=3)
        d.rectangle([x0 + w * lo, by - 9, x0 + w * hi, by + 9], fill=(90, 96, 106, 255))
        if p is not None:
            mx = x0 + w * float(np.clip(p, 0, 1))
            d.ellipse([mx - 11, by - 11, mx + 11, by + 11], fill=WHITE + (255,))
        d.text((x0, by + 18), lab_lo, font=F["xs"], fill=GREY + (255,))
        d.text((x0 + w, by + 18), lab_hi, font=F["xs"], fill=GREY + (255,), anchor="ra")
        if p is not None:
            d.text((x0 + w / 2, by + 18), f"score {p:.2f}", font=F["xs"], fill=WHITE + (255,), anchor="ma")

    def emit(self, f):
        self.writer.write(f)

    # ---- segments ----
    def play(self, a, b, layers, tag=None, slow_from=None, slow_to=None, half=False):
        i0, i1 = int(round((a - self.t0) * self.fps)), int(round((b - self.t0) * self.fps))     # a, b on the video clock
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        self.gate = dl.Gate(self.ts, self.ps)
        for t in np.arange(0, a, 0.5):                      # warm the detector's on/off memory
            self.gate(float(t))
        prev = None
        for i in range(i0, i1):
            ok, fr = self.cap.read()
            if not ok:
                break
            tv = i / self.fps + self.t0
            slow = slow_from is not None and slow_from <= tv < (slow_to if slow_to is not None else 1e9)
            img = self.layered(fr, i, layers, tag)
            if slow and prev is not None:
                for k in (1, 2):
                    self.emit(cv2.addWeighted(prev, 1 - k / 3, img, k / 3, 0))
            elif half and prev is not None:
                self.emit(cv2.addWeighted(prev, 0.5, img, 0.5, 0))
            self.emit(img)
            prev = img

    def freeze(self, at, layers, head, sub, dur=4.2):
        i = int(round((at - self.t0) * self.fps))
        fr = self.frame_at(i)
        self.gate = dl.Gate(self.ts, self.ps)
        for t in np.arange(0, at, 0.5):
            self.gate(float(t))
        base = self.layered(fr, i, set())
        over = self.layered(fr, i, layers)
        n = int(dur * self.fps)
        for k in range(n):
            a = min(1.0, k / (0.6 * self.fps))
            mix = cv2.addWeighted(base, 1 - min(1.0, a * 1.4), over, min(1.0, a * 1.4), 0)
            dim = 1 - 0.62 * a
            img = Image.fromarray(cv2.cvtColor((mix * dim).astype(np.uint8), cv2.COLOR_BGR2RGB)).convert("RGBA")

            def draw(d):
                d.text((120, H // 2 - 150), head, font=F["h"], fill=WHITE + (255,))
                y = H // 2 - 20
                for line in sub.split("\n"):
                    d.text((124, y), line, font=F["s"], fill=(215, 220, 228, 255))
                    y += 52
            img = Image.alpha_composite(img, text_layer(draw, min(1.0, max(0.0, (k - 0.25 * self.fps) / (0.6 * self.fps)))))
            self.emit(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))

    def card(self, blocks, dur):
        n = int(dur * self.fps)
        for k in range(n):
            a = min(1.0, k / (0.7 * self.fps))
            out_a = min(1.0, (n - k) / (0.4 * self.fps))

            def draw(d):
                for x, y, s, font, col in blocks:
                    d.text((x, y), s, font=F[font], fill=col + (255,))
            img = Image.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 255)), text_layer(draw, min(a, out_a)))
            self.emit(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))

    def white(self, lines, dur):
        """One centred block of text on white, fading in and out. lines = [(text, CARD key, colour)]"""
        n = int(dur * self.fps)
        for k in range(n):
            a = min(1.0, k / (0.35 * self.fps)); o = min(1.0, (n - k) / (0.25 * self.fps))

            def draw(d):
                total = sum(CARD[key][1] * 1.25 for _, key, _ in lines)
                y = (H - total) / 2
                for txt, key, col in lines:
                    f = fit_font(d, txt, key, W - 160)
                    d.text(((W - d.textlength(txt, font=f)) / 2, y), txt, font=f, fill=col + (255,))
                    y += CARD[key][1] * 1.25
            img = Image.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 255)), text_layer(draw, min(a, o)))
            self.emit(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))

    def stat(self, lines, dur=3.4):
        """Centred stat card on white, fading like white(). lines = [(text, font file, size, colour)]"""
        n = int(dur * self.fps)
        for k in range(n):
            a = min(1.0, k / (0.35 * self.fps)); o = min(1.0, (n - k) / (0.25 * self.fps))

            def draw(d):
                fs = []
                for txt, name, size, col in lines:
                    f = fnt(name, size)
                    while d.textlength(txt, font=f) > W - 160 and size > 20:
                        size -= 2
                        f = fnt(name, size)
                    fs.append((txt, f, size, col))
                total = sum(z * 1.25 for _, _, z, _ in fs)
                y = (H - total) / 2
                for txt, f, size, col in fs:
                    d.text(((W - d.textlength(txt, font=f)) / 2, y), txt, font=f, fill=col + (255,))
                    y += size * 1.25
            img = Image.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 255)), text_layer(draw, min(a, o)))
            self.emit(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))

    def logo(self, dur):
        lg = Image.open(ROOT / "tools/mvp/assets/rncv_lockup.png").convert("RGBA")
        w = 1000
        lg = lg.resize((w, int(lg.height * w / lg.width)), Image.LANCZOS)
        n = int(dur * self.fps)
        for k in range(n):
            al = min(1.0, k / (0.5 * self.fps), (n - k) / (0.3 * self.fps))
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); lay.paste(lg, ((W - w) // 2, (H - lg.height) // 2), lg)
            lay.putalpha(lay.getchannel("A").point(lambda v: int(v * al)))
            img = Image.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 255)), lay)
            self.emit(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))


FIGHT_ID = ""


def reveal_facts(S, row):
    """Owner's labels next to the computer's calls: the ONLY use of labels in this video."""
    start = float(row["video_time_start"])
    end = float(row["video_time_end"])
    sw = [(float(t), f.split("=")[0], f.split("=")[1]) for t, f in (x.split(":", 1) for x in row["state_changes"].split(">"))]
    arm_t = start + next(t for t, k, v in sw if k == "choke_arm_position")
    arm_v = next(v for t, k, v in sw if k == "choke_arm_position")
    first = row["choke_arm_position"]
    early = [p for t, p in S.reads if start <= t < arm_t]
    late = [p for t, p in S.reads if arm_t <= t <= end]
    word = lambda ps: ("no read", None) if not ps else (("UNDER CHIN" if np.mean(ps) >= S.hi else "OVER JAW" if np.mean(ps) <= S.lo else "NOT SURE"), float(np.mean(ps)))
    gate = dl.Gate(S.ts, S.ps)
    on_t = [float(t) for t in S.ts if gate(float(t))[0]]
    first_on = on_t[0] if on_t else None
    inside = [float(p) >= dl.TH_ON for t, p in zip(S.ts, S.ps) if start <= t <= end]
    outside = [float(p) >= dl.TH_ON for t, p in zip(S.ts, S.ps) if not start <= t <= end]
    return dict(start=start, end=end, arm_t=arm_t, first=first, later=arm_v, early=word(early), late=word(late), n_early=len(early), n_late=len(late),
                first_on=first_on, in_share=float(np.mean(inside)) if inside else 0.0, out_share=float(np.mean(outside)) if outside else 0.0)


ALL = {"boxes", "ref", "neck", "arm", "det", "light"}


def title_lines(row):
    """Names from the label row; event, date and weight class from the labeling queue (no typing from memory)."""
    q = next((r for r in csv.DictReader(open(ROOT / "phase3_labels/labeling_queue_successes.csv", encoding="utf-8"))
              if r["fight_id"] == row["fight_id"]), None)
    lines = [(f"{row['attacker']} VS {row['defender']}", "name")]
    if q:
        from datetime import date
        dt = date.fromisoformat(q["date"])
        lines += [(f"{q['event']}, {dt.day} {dt.strftime('%b %Y')}", "sub"), (q["weight_class"].replace(" Bout", " bout"), "sub")]
    return lines


def setup(clip):
    global FIGHT_ID
    rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["video_url"] == clip.name]
    if not rows:
        raise SystemExit(f"{clip.name} is not a labeled fight (needed only for the model splits and the slow motion)")
    if clip.name not in DEMOS:
        raise SystemExit(f"add the step moments for {clip.name} to DEMOS first")
    row = rows[0]
    FIGHT_ID = row["fight_id"]
    return row, Show(clip, analyse(clip, row["attacker"]))


def finish_video(S, tmp, out):
    S.writer.release()
    ff = shutil.which("ffmpeg")
    if not ff:
        cand = sorted(Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/**/ffmpeg.exe"))
        ff = str(cand[0]) if cand else None
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
    else:
        tmp.replace(out)
    print("wrote", out)


def render(clip, out, trial=None):
    row, S = setup(clip)
    cfg = DEMOS[clip.name]
    tmp = out.with_suffix(".tmp.mp4")
    S.writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), S.fps, (W, H))
    end = float(row["video_time_end"])
    dur = min(float(S.ts[-1]), S.t0 + len(S.A["frames"]) * 2 / S.fps)
    if trial:
        S.play(trial[0], min(trial[1], dur), ALL, slow_from=end - 1.2, slow_to=end + 0.5)
        return finish_video(S, tmp, out)
    step = lambda title, sub: S.white([(title, "bold", INK)] + [(ln, "sub", MUTED) for ln in sub.split(chr(10))], 2.9 + 0.5 * sub.count(chr(10)))
    title = cfg.get("title") or title_lines(row)
    G, B_ = "GARABD.TTF", "GARA.TTF"
    cards = {
        "A": [("76%", G, 260, GOLD), ("of choke frames: both fighters found,", B_, 66, INK), ("referee removed", B_, 66, INK), ("16 attempts", B_, 44, MUTED)],
        "B": [("72%", G, 260, GOLD), ("shown one choke under the chin and one over the jaw,", B_, 58, INK),
              ("it picks the under-chin one 72% of the time", B_, 58, INK), ("84 attempts, each scored by a model that never saw that fight", B_, 40, MUTED)],
        "C": [("105 of 117", G, 230, GOLD), ("back attacks found", B_, 66, INK), ("only 0.6 false alarms a minute", B_, 66, INK),
              ("58 fights, each scored by a model that never saw it", B_, 40, MUTED)],
        "D": [("6 of 6 caught", G, 230, GOLD), ("under 1 false alarm a minute", B_, 66, INK), ("in our newest test, on fights it never saw", B_, 66, INK),
              ("This demo: the same recipe, retrained without this fight.", B_, 40, MUTED)],
    }
    S.logo(3.2)
    S.white([("What makes a choke finish?", "mid", INK), ("Can a computer see it?", "mid", MUTED)], 3.6)
    S.white([(t, k, INK if k == "name" else MUTED) for t, k in title], 3.6)
    S.play(*cfg["open"], set())
    step("Find the fighters.", "YOLO11m-pose, fine-tuned on the Harmony4D MMA\nand VICOS BJJ datasets.")
    S.play(*cfg["boxes"], {"boxes"}, half=True)
    step("Drop the referee.", "The referee wears a shirt. Fighters don't.\nWe check each person's torso.")
    S.play(*cfg.get("ref", cfg["boxes"]), {"boxes", "ref"}, half=True)
    S.stat(cards["A"])
    step("Crop the neck.", "One of the strongest signs of a finish:\nthe arm under the neck, not over the jaw.\nSo we crop the heads.")
    S.play(*cfg["neck"], {"boxes", "ref", "neck", "pip"})
    step("Read the arm.", "OpenAI's CLIP scores each crop:\nunder the chin, or over the jaw.")
    S.play(*cfg["arm"], {"boxes", "ref", "neck", "pip", "arm"})
    S.stat(cards["B"])
    step("Spot the back attack.", "A second model looks at the whole pile twice a second,\n"
         "referee included. Its CLIP keeps only the middle square.")
    S.play(*cfg["clipsq"], {"boxes", "clipsq", "det"})
    S.stat(cards["C"])
    step("Is a choke on?", "A third model reads the neck crop once a second.")
    S.stat(cards["D"])
    S.play(*cfg["light"], {"boxes", "ref", "neck", "light"})
    S.white([("Now, all at once.", "bold", INK), ("Back to the start of the attack.", "sub", MUTED)], 2.6)
    S.play(cfg["full"], min(dur, cfg.get("stop", dur)), ALL, slow_from=end - 1.2, slow_to=end + 0.5)
    S.logo(3.6)
    finish_video(S, tmp, out)


def stills(clip, times, folder):
    """Single frames with every panel (and one set with the detector's CLIP square), for checking before a render."""
    _, S = setup(clip)
    folder.mkdir(parents=True, exist_ok=True)
    for t in times:
        i = int(round((t - S.t0) * S.fps))
        S.gate = dl.Gate(S.ts, S.ps)
        for u in np.arange(0, t, 0.5):
            S.gate(float(u))
        fr = S.frame_at(i)
        for name, layers in (("all", ALL), ("clipsq", {"boxes", "clipsq", "det"})):
            f = folder / f"{clip.stem}_{t:05.1f}s_{name}.png"
            cv2.imwrite(str(f), S.layered(fr, i, layers))
            print("wrote", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--stage", default="all", choices=["all", "analyse"])
    ap.add_argument("--out", default="")
    ap.add_argument("--trial", nargs=2, type=float, metavar=("FROM", "TO"), help="render only this window, every panel on")
    ap.add_argument("--stills", default="", help="comma-separated seconds: write still frames and stop")
    a = ap.parse_args()
    clip = Path(a.clip)
    if a.stills:
        stills(clip, [float(x) for x in a.stills.split(",")], ROOT / "data/mvp/stills")
    elif a.stage == "analyse":
        r = next(r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["video_url"] == clip.name)
        A = analyse(clip, r["attacker"])
        print("frames", len(A["frames"]), "margin", A["margin"], "reads", sum(f["p"] is not None for f in A["frames"]))
    else:
        out = Path(a.out) if a.out else ROOT / "data/mvp" / f"{clip.stem}_blind{'_trial' if a.trial else ''}.mp4"
        render(clip, out, a.trial)
