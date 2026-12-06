"""Preview of the white, one-line-at-a-time title cards. python -I tools/mvp/title_preview.py -> data/mvp/title_preview/ (git-ignored)"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/mvp/title_preview"; OUT.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
INK, GREY = (16, 16, 18), (134, 134, 142)
font = lambda n, s: ImageFont.truetype(f"C:/Windows/Fonts/{n}.ttf", s)
logo = Image.open(ROOT / "tools/mvp/assets/rncv_wordmark.png")

def card(lines, dark=False, logo_card=False):
    bg = (0, 0, 0) if dark else (255, 255, 255)
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    if logo_card:
        w = 1120; l = logo.resize((w, int(logo.height * w / logo.width)), Image.LANCZOS)
        im.paste(l, ((W - w) // 2, (H - l.height) // 2), l); return im
    total = sum(sz * 1.25 for _, _, sz, _ in lines); y = (H - total) / 2
    for txt, fn, sz, col in lines:
        f = font(fn, sz); w = d.textlength(txt, font=f)
        d.text(((W - w) / 2, y), txt, font=f, fill=col); y += sz * 1.25
    return im

cards = [
    card([], logo_card=True),
    card([("Rear naked choke.", "segoeuisl", 170, INK)]),
    card([("Computer vision.", "segoeuisl", 170, INK)]),
    card([("What makes a choke finish?", "segoeuisl", 120, INK), ("Can a computer see it?", "segoeuisl", 120, GREY)]),
    card([("Pantoja vs. Asakura.", "seguisb", 130, INK), ("Flyweight title fight.", "segoeuisl", 70, GREY)]),
    card([("Find the fighters.", "seguisb", 150, (255, 255, 255)), ("YOLO11m-pose, fine-tuned on grappling images.", "segoeuil", 54, (150, 150, 158))], dark=True),
]
for i, c in enumerate(cards, 1): c.save(OUT / f"title_{i}.png")
tw, th = 960, 540; sheet = Image.new("RGB", (tw * 2 + 30, th * 3 + 40), (214, 214, 220))
for i, c in enumerate(cards):
    sheet.paste(c.resize((tw, th), Image.LANCZOS), (10 + (i % 2) * (tw + 10), 10 + (i // 2) * (th + 10)))
sheet.save(OUT / "title_sheet.png"); print(sheet.size)
