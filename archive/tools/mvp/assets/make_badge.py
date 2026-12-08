"""RNCV octagon badge prototype (black belt). python -I tools/mvp/assets/make_badge.py"""
import math, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_logo as m

N, S = 1600, 3            # canvas, supersample
INK, RED = (16, 16, 18), (214, 20, 44)
SILVER, PAPER, WHITE = (196, 199, 205), (243, 244, 246), (255, 255, 255)
SK = math.tan(math.radians(12))
im = Image.new("RGBA", (N * S, N * S), (255, 255, 255, 0))
d = ImageDraw.Draw(im)
P = lambda x, y: (x * S, y * S)

def octagon(r, fill):
    pts = [(800 + r * math.cos(math.radians(22.5 + 45 * k)), 800 + r * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
    d.polygon([P(*p) for p in pts], fill=fill)
octagon(780, SILVER); octagon(745, INK); octagon(690, PAPER)

# wordmark
polys, w = m.layout()
s, ox, oy = 2.55, 800 - (w + 100 * SK) * 2.55 / 2, 450
T = lambda x, y: P(ox + (x + (100 - y) * SK) * s, oy + y * s)
for i, (o, holes) in enumerate(polys):
    col = RED if i == 3 else INK
    pts = [T(*p) for p in o]
    d.polygon(pts, fill=col)
    d.line(pts + [pts[0]], fill=col, width=9 * S // 2, joint="curve")   # soften corners
    for h in holes:
        d.polygon([T(*p) for p in h], fill=PAPER)
# lens dot in the C opening (index 2): offset of C = R(74)+N(78)+2 gaps
cx0 = 74 + 78 + 2 * m.GAP
c = T(cx0 + 50, 50); r = 13 * s * S
d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=RED)
r2 = 4.2 * s * S
d.ellipse((c[0] - r * .35 - r2, c[1] - r * .35 - r2, c[0] - r * .35 + r2, c[1] - r * .35 + r2), fill=WHITE)

# subtitle (UFC-style: big first letters)
def spaced(txt, y, col, big=44, small=30, gap=5):
    fb = ImageFont.truetype("C:/Windows/Fonts/arialbi.ttf", big * S)
    fs = ImageFont.truetype("C:/Windows/Fonts/arialbi.ttf", small * S)
    parts, tw = [], 0
    for wi, word in enumerate(txt.split()):
        for ci, ch in enumerate(word):
            f = fb if ci == 0 else fs
            wd = d.textlength(ch, font=f) + gap * S
            parts.append((ch, f, wd)); tw += wd
        parts.append((" ", fs, 18 * S)); tw += 18 * S
    x = N * S / 2 - tw / 2
    for ch, f, wd in parts:
        d.text((x, y * S), ch, font=f, fill=col, anchor="ls"); x += wd
spaced("REAR NAKED CHOKE", 790, INK)
spaced("COMPUTER VISION", 852, RED)

# black belt
BELT = (22, 22, 24); EDGE = (60, 60, 64)
def belt_poly(p, fill): d.polygon([P(*q) for q in p], fill=fill)
y0, y1 = 930, 1020
belt_poly([(70, y0), (1530, y0), (1530, y1), (70, y1)], BELT)
for yy in (y0 + 9, y1 - 9):                 # stitching
    for x in range(86, 1520, 22):
        d.line([P(x, yy), P(x + 11, yy)], fill=(120, 120, 126), width=2 * S)
belt_poly([(70, y0), (1530, y0), (1530, y0 + 5), (70, y0 + 5)], EDGE)
# tails
belt_poly([(742, y1 - 10), (835, y1 - 10), (905, 1330), (800, 1350)], (28, 28, 31))
belt_poly([(765, y1 - 10), (858, y1 - 10), (730, 1300), (640, 1275)], BELT)
# rank bars on one tail end
for k, yy in enumerate((1262, 1292)):
    d.line([P(660 + k * 4, yy - 12 - k * 4), P(718 + k * 4, yy + 8 - k * 4)], fill=RED, width=7 * S)
# knot
belt_poly([(716, 935), (884, 935), (900, 1015), (700, 1015)], (34, 34, 38))
belt_poly([(716, 935), (884, 935), (878, 952), (722, 952)], EDGE)
d.line([P(740, 975), P(860, 975)], fill=(90, 90, 96), width=3 * S)

out = Path(__file__).resolve().parent
im = im.resize((N, N), Image.LANCZOS)
im.save(out / "rncv_badge_clear.png")
bg = Image.new("RGBA", (N, N), WHITE); bg.alpha_composite(im); bg.save(out / "rncv_badge_white.png")
print("ok")
