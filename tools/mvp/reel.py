"""RNCV reel with no broadcast footage: docs/media/rncv_reel.mp4 (1280x720, 30 fps, under 90 seconds, a few MB).

    python tools/mvp/demo.py data/clips/demos/oliveira_gamrot.mp4.webm --no-pixels
    python tools/mvp/reel.py [--trial] [--stills DIR]

    python tools/mvp/demo.py data/clips/demos/oliveira_gamrot.mp4.webm --out data/mvp/oliveira_gamrot.mp4_demo.mp4
    python tools/mvp/reel.py --footage      # data/mvp/rncv_reel_footage.mp4: real broadcast pixels, stays local (git-ignored)

Timeline: logo, one-line white cards (what is measured, the 116 labeled attempts), the derived-data replay of
Oliveira vs Gamrot with captions (3 s before the attempt to 27 s after, 2x in the middle), what moves the odds
(v0.8b), the pre-registered test, what a computer can and cannot see yet, the explorer link, logo.
White cards use the look of tools/mvp/blind_demo.py (Garamond, ink on white, bold gold numbers).
The replay part comes only from data/mvp/oliveira_gamrot.mp4_nopixels.mp4 (no broadcast pixels) unless --footage.
The three odds multipliers on the cards are read from the 116-attempt v0.8b fit and checked against the card text.
--trial renders only cards 1-5 to data/mvp/rncv_reel_trial.mp4; --stills DIR saves one still per card and one per caption.
"""
import csv
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model")]
FOOTAGE, TRIAL = "--footage" in sys.argv, "--trial" in sys.argv
STILLS = Path(sys.argv[sys.argv.index("--stills") + 1]) if "--stills" in sys.argv else None
FFMPEG = shutil.which("ffmpeg")
W, H, FPS, FADE = 1280, 720, 30, 0.3
SRC = ROOT / f"data/mvp/oliveira_gamrot.mp4_{'demo' if FOOTAGE else 'nopixels'}.mp4"
OUT = ROOT / ("data/mvp/rncv_reel_trial.mp4" if TRIAL else "data/mvp/rncv_reel_footage.mp4" if FOOTAGE else "docs/media/rncv_reel.mp4")
ATTEMPT_START, CLIP_START = 34.66, 26.66          # video seconds: the attempt, and where the replay mp4 starts (demo.py: attempt - 8 s)
# speed map in attempt-relative seconds: (from, to, speed)
SPEED_MAP = [(-3.0, 16.0, 1.0), (16.0, 22.5, 2.0), (22.5, 27.0, 1.0)]
CAPTIONS = [(-3.0, -0.2, "A detector trained without this fight flags the back attack"),
            (0.5, 11.9, "Arm under the chin, wrist grip: the model says 55%"),
            (12.1, 15.5, "The grip locks into a figure-four and the hand hides: 83%"),
            (15.5, 24.0, "HP, Gamrot’s estimated air, is spent. He hasn’t tapped, so it holds at 5"),
            (24.2, 27.0, "He taps after 24 s on the neck")]
# white-card look copied from tools/mvp/blind_demo.py (1920x1080 sizes scaled to 1280x720)
INK, MUTED, GOLD = (16, 16, 18), (110, 110, 118), (214, 150, 0)
FONT, FONT_B = "C:/Windows/Fonts/GARA.TTF", "C:/Windows/Fonts/GARABD.TTF"
BASE, NUM, SMALL, MINSIZE = 74, 130, 38, 34


def odds():
    """Odds multipliers of the 116-attempt v0.8b fit, as charts.py computes them."""
    import model_v07 as m
    import run_v07_coach as rc
    import state_model as sm
    import v08b_labels
    rc.setup(); sm.load = v08b_labels.load; sm.USE_FATIGUE = False
    rows = sm.load(); m.D0.update(m.round_d0(rows))
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    cards = list(csv.DictReader(open(m.HERE / "priors_v07.csv", encoding="utf-8")))
    beta, _ = rc.fit_cov(rows, cards)
    return len(rows), {f: math.exp(beta[2 + n]) for n, f in enumerate(m.FEATS)}


def cards_text():
    n, mult = odds()
    got = {k: f"{mult[k]:.1f}" for k in ("arm_under", "grip_f4", "hand_tucked")}
    assert n == 116 and got == {"arm_under": "4.3", "grip_f4": "3.5", "hand_tucked": "2.5"}, (n, got)
    # (main line with **accent** numbers, small grey line or None)
    return [
        ("[logo]", None),
        ("Commentators say a choke is “in deep”.", None),
        ("This project measures it.", None),
        (f"**{n}** UFC chokes, every one labeled by hand.", None),
        ("No fight footage, only the poses a computer drew.", None),
        ("[replay]", None),
        ("What moves the odds?", "×2 = the odds of a finish double"),
        (f"Arm under the chin: **×{got['arm_under']}**", None),
        (f"Figure-four grip: **×{got['grip_f4']}**", None),
        (f"Choking hand hidden: **×{got['hand_tucked']}**", None),
        ("Estimates, not proof. The ranges are wide.", None),
        ("The real test’s rules were set in advance.", None),
        ("It runs once, at about **150** attempts.", None),
        ("Can a computer see it on its own?", None),
        ("**Partly.**", None),
        ("It spots back attacks, with many false alarms.", None),
        ("A “choke likely” light caught **6 of 6** new attempts.", "In 3 fights it never saw. A small test."),
        ("It can’t reliably read the grip or arm position yet.", None),
        ("Try the model yourself", "nathanielbierig.github.io/RNCV/explorer"),
        ("[logo]", None),
    ]


def fnt(name, size):
    return ImageFont.truetype(name, size)


SHRUNK = []


def text_card(main, small, idx):
    """One centred line (accent runs in bold gold, bigger); shrinks instead of wrapping."""
    parts = [(t, i % 2 == 1) for i, t in enumerate(re.split(r"\*\*(.+?)\*\*", main)) if t]
    scale = 1.0
    only_num = len(parts) == 1 and parts[0][1]
    while True:
        def font(acc):
            return fnt(FONT_B, int((BASE * 2.6 if only_num else NUM) * scale)) if acc else fnt(FONT, int(BASE * scale))
        img = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(img)
        width = sum(d.textlength(t, font=font(a)) for t, a in parts)
        if width <= W - 120 or BASE * scale <= MINSIZE:
            break
        scale -= 0.02
    if scale < 1.0:
        SHRUNK.append((idx, round(BASE * scale)))
    y = H / 2 - (30 if small else 0)
    x = (W - width) / 2
    for t, a in parts:
        f = font(a)
        d.text((x, y), t, font=f, fill=GOLD if a else INK, anchor="ls" if not only_num else "ls")
        x += d.textlength(t, font=f)
    if small:
        sf, ss = fnt(FONT, SMALL), SMALL
        while d.textlength(small, font=sf) > W - 120:
            ss -= 2; sf = fnt(FONT, ss)
        d.text((W / 2, y + 70), small, font=sf, fill=MUTED, anchor="mm")
    return np.array(img)[:, :, ::-1].copy()


def logo_card():
    lg = Image.open(ROOT / "tools/mvp/assets/rncv_wordmark.png").convert("RGBA")
    w = 760
    lg = lg.resize((w, int(lg.height * w / lg.width)), Image.LANCZOS)
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    img.paste(lg, ((W - w) // 2, (H - lg.height) // 2), lg)
    return np.array(img.convert("RGB"))[:, :, ::-1].copy()


def to_white(frame, k):
    return (frame.astype(np.float32) * k + 255.0 * (1 - k)).astype(np.uint8)


def caption(frame, text):
    """Band at the bottom of the replay pane only; the side panel stays clear."""
    pane = int(W * 1180 / 1600)
    img = Image.fromarray(frame[:, :, ::-1]); d = ImageDraw.Draw(img, "RGBA")
    size = 30; font = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", size)
    while font.getlength(text) > pane - 50:
        size -= 1; font = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", size)
    d.rectangle((0, H - 96, pane - 2, H - 50), fill=(13, 16, 22, 215))
    d.text((pane / 2, H - 73), text, font=font, fill=(235, 238, 242), anchor="mm")
    return np.array(img)[:, :, ::-1].copy()


def rel_at(i):
    """Attempt-relative second shown at output frame i of the replay, and the total frame count."""
    t = 0.0
    for a, b, s in SPEED_MAP:
        seg = (b - a) / s * FPS
        if i < t + seg:
            return a + (i - t) * s / FPS
        t += seg
    return None


def main():
    texts = cards_text()
    if TRIAL:
        texts = texts[:5]
    enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT)],
                           stdin=subprocess.PIPE)
    if STILLS:
        STILLS.mkdir(parents=True, exist_ok=True)
    total, lengths, written = 0, [], 0

    def emit(fr):
        nonlocal written
        enc.stdin.write(fr.tobytes()); written += 1

    for idx, (main_t, small) in enumerate(texts, 1):
        if main_t == "[replay]":
            cap = cv2.VideoCapture(str(SRC)); sfps = cap.get(cv2.CAP_PROP_FPS)
            last = int((CLIP_START - CLIP_START + 8.0 + SPEED_MAP[0][0]) * sfps) - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, last + 1)
            n = sum(int((b - a) / s * FPS) for a, b, s in SPEED_MAP)
            shown = {}
            frame = None
            for i in range(n):
                rel = rel_at(i)
                want = int((8.0 + rel) * sfps)
                while last < want:
                    ok, f = cap.read(); assert ok, f"replay ended at rel {rel:.1f}"
                    last += 1; frame = f
                out = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                cap_t = next((c for a, b, c in CAPTIONS if a <= rel < b), None)
                if cap_t:
                    out = caption(out, cap_t)
                    shown[cap_t] = shown.get(cap_t, 0) + 1
                    if STILLS and cap_t not in [k for k in shown if k == "_saved"]:
                        pass
                k = min(1.0, (i + 1) / (FADE * FPS), (n - i) / (FADE * FPS))
                if STILLS:
                    for ci, (a, b, c) in enumerate(CAPTIONS, 1):
                        if abs(rel - (a + b) / 2) < 0.5 / FPS * (2 if rel > 16 else 1) and not (STILLS / f"06_caption{ci}.png").exists():
                            cv2.imwrite(str(STILLS / f"06_caption{ci}.png"), out)
                emit(to_white(out, k))
            lengths.append((idx, n / FPS)); total += n
            print("caption real-time seconds:", {c[:34]: round(v / FPS, 2) for c, v in shown.items()})
            continue
        base = logo_card() if main_t == "[logo]" else text_card(main_t, small, idx)
        chars = len(re.sub(r"\*\*", "", main_t)) + (len(small) if small else 0)
        dur = 2.5 if main_t == "[logo]" else min(3.5, max(1.8, 1.0 + 0.04 * chars))
        n = int(round(dur * FPS))
        for i in range(n):
            k = min(1.0, (i + 1) / (FADE * FPS), (n - i) / (FADE * FPS))
            fr = to_white(base, k)
            if STILLS and i == n // 2:
                cv2.imwrite(str(STILLS / f"{idx:02d}.png"), fr)
            emit(fr)
        lengths.append((idx, dur))
    enc.stdin.close(); enc.wait()
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB, {written / FPS:.1f} s")
    print("card seconds:", [(i, round(d, 2)) for i, d in lengths])
    print("shrunk (card, px):", SHRUNK)


if __name__ == "__main__":
    main()
