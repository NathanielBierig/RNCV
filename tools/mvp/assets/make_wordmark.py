"""Final RNCV wordmark (red corner RN + split C + blue V, stoppage stripe, eye in the C).
Source of truth is the design canvas; this is the same geometry as a script so the video can use it.
    python -I tools/mvp/assets/make_wordmark.py   ->  rncv_wordmark.svg / .png (transparent) / _white.png
"""
import math
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
RED, BLUE = (214, 20, 44), (31, 79, 216)
SLANT, SX, SY, GAP, RD, SW = math.tan(math.radians(16)), 3.1, 3.0, 16, 7, 9
L = [(80, [[0,0],[62,0],[80,16],[80,44],[68,56],[80,100],[54,100],[45,66],[24,66],[24,100],[0,100]], [[[24,22],[54,22],[54,42],[24,42]]]),
     (84, [[0,0],[24,0],[60,56],[60,0],[84,0],[84,100],[60,100],[24,44],[24,100],[0,100]], []),
     (80, [[14,0],[80,0],[80,22],[38,22],[24,34],[24,66],[38,78],[80,78],[80,100],[14,100],[0,86],[0,14]], []),
     (86, [[0,0],[26,0],[43,64],[60,0],[86,0],[56,100],[30,100]], [])]
tot = sum(w for w, _, _ in L) + GAP * 3
OX, OY = 800 - (tot + 100 * SLANT) * SX / 2, 700 - 50 * SY
T = lambda x, y: (OX + (x + (100 - y) * SLANT) * SX, OY + y * SY)
xs, x0 = [], 0
for w, _, _ in L:
    xs.append(x0); x0 += w + GAP
rx, nx, cx = xs[0], xs[1], xs[2]
cut = cx + 40
S = 3

def P(pts, off=0): return [(a * S, b * S) for a, b in (T(x + off, y) for x, y in pts)]
def letter(dr, i, col):
    w, o, holes = L[i]
    ring = P(o, xs[i]); dr.polygon(ring, fill=col + (255,))
    dr.line(ring + [ring[0]], fill=col + (255,), width=RD * S, joint="curve")
    for h in holes:
        hp = P(h, xs[i]); dr.polygon(hp, fill=(0, 0, 0, 0)); dr.line(hp + [hp[0]], fill=col + (255,), width=RD * S, joint="curve")

def build():
    W = 1600 * S
    im = Image.new("RGBA", (W, W), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    letter(d, 0, RED); letter(d, 1, RED); letter(d, 3, BLUE)
    for col, side in ((RED, "L"), (BLUE, "R")):
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); letter(ImageDraw.Draw(lay), 2, col)
        m = Image.new("L", im.size, 0)
        poly = [[-400,-300],[cut,-300],[cut,400],[-400,400]] if side == "L" else [[cut,-300],[900,-300],[900,400],[cut,400]]
        ImageDraw.Draw(m).polygon(P(poly), fill=255)
        im.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", im.size, 0), m))
    for x, w in ((nx, 84), (cx, 80)):
        d.polygon(P([[x-8,50-SW/2],[x+w+8,50-SW/2],[x+w+8,50+SW/2],[x-8,50+SW/2]]), fill=(0, 0, 0, 0))
    ix, iy = T(cx + 52, 50); ew, eh = 54, 60
    q = lambda a, c, b, t: ((1-t)**2*a[0]+2*(1-t)*t*c[0]+t*t*b[0], (1-t)**2*a[1]+2*(1-t)*t*c[1]+t*t*b[1])
    A, B = (ix-ew, iy), (ix+ew, iy)
    pts = [q(A, (ix, iy-eh), B, t/40) for t in range(41)] + [q(B, (ix, iy+eh), A, t/40) for t in range(1, 41)]
    pts = [(a*S, b*S) for a, b in pts]
    d.line(pts, fill=BLUE+(255,), width=8*S, joint="curve")
    r = 17 * S; d.ellipse((ix*S-r, iy*S-r, ix*S+r, iy*S+r), fill=BLUE+(255,))
    box = im.getbbox(); pad = 40 * S
    im = im.crop((box[0]-pad, box[1]-pad, box[2]+pad, box[3]+pad))
    return im.resize((im.width // S, im.height // S), Image.LANCZOS)

def svg():
    f = lambda q: "%.1f,%.1f" % q
    path = lambda i: " ".join("M" + " L".join(f(T(x + xs[i], y)) for x, y in r) + " Z" for r in [L[i][1]] + L[i][2])
    poly = lambda pts: " ".join(f(T(x, y)) for x, y in pts)
    ix, iy = T(cx + 52, 50); ew, eh = 54, 60
    eye = f"M{ix-ew:.1f},{iy:.1f} Q{ix:.1f},{iy-eh:.1f} {ix+ew:.1f},{iy:.1f} Q{ix:.1f},{iy+eh:.1f} {ix-ew:.1f},{iy:.1f} Z"
    st = lambda c: f'fill="{c}" fill-rule="evenodd" stroke="{c}" stroke-width="{RD}" stroke-linejoin="round"'
    bands = " ".join(f'<polygon points="{poly([[x-8,50-SW/2],[x+w+8,50-SW/2],[x+w+8,50+SW/2],[x-8,50+SW/2]])}" fill="#ffffff"/>' for x, w in ((nx, 84), (cx, 80)))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="250 500 1100 400" role="img" aria-label="RNCV">'
            f'<defs><clipPath id="l"><polygon points="{poly([[-400,-300],[cut,-300],[cut,400],[-400,400]])}"/></clipPath>'
            f'<clipPath id="r"><polygon points="{poly([[cut,-300],[900,-300],[900,400],[cut,400]])}"/></clipPath></defs>'
            f'<path d="{path(0)}" {st("#d6142c")}/><path d="{path(1)}" {st("#d6142c")}/>'
            f'<g clip-path="url(#l)"><path d="{path(2)}" {st("#d6142c")}/></g><g clip-path="url(#r)"><path d="{path(2)}" {st("#1f4fd8")}/></g>'
            f'<path d="{path(3)}" {st("#1f4fd8")}/>{bands}'
            f'<path d="{eye}" fill="none" stroke="#1f4fd8" stroke-width="8" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="17" fill="#1f4fd8"/></svg>')

def _line(text, color, big, small, stretch=1.55, space=9, skew=math.tan(math.radians(12)), font="C:/Windows/Fonts/AGENCYB.TTF"):
    """One subtitle line in wide, slanted small caps (first letters larger), like the UFC lettering."""
    from PIL import ImageFont
    fb, fs = ImageFont.truetype(font, big), ImageFont.truetype(font, small)
    dummy = ImageDraw.Draw(Image.new("L", (1, 1)))
    parts, x = [], 0
    for ch_i, ch in enumerate(text):
        first = ch_i == 0 or text[ch_i - 1] == " "
        f = fb if first else fs
        c = ch.upper()
        parts.append((c, f, x)); x += dummy.textlength(c, font=f) + (space if c != " " else space * 2)
    H = int(big * 1.5); im = Image.new("RGBA", (int(x) + 40, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for c, f, px in parts:
        d.text((20 + px, H * 0.78), c, font=f, fill=color + (255,), anchor="ls")
    im = im.resize((int(im.width * stretch), im.height), Image.LANCZOS)
    cy = H * 0.5
    return im.transform(im.size, Image.AFFINE, (1, skew, -skew * cy, 0, 1, 0), Image.BICUBIC)

def lockup(line1="Rear Naked Choke", line2="Computer Vision"):
    wm = build()
    a, b = _line(line1, RED, 150, 112), _line(line2, BLUE, 150, 112)
    w = wm.width; gap = 10
    out = Image.new("RGBA", (w, wm.height + a.height + b.height - 60), (0, 0, 0, 0))
    out.alpha_composite(wm, (0, 0))
    y = wm.height - 50
    for im in (a, b):
        sc = min(1.0, 0.62 * w / im.width)
        im2 = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
        out.alpha_composite(im2, ((w - im2.width) // 2, y)); y += im2.height - gap
    return out.crop(out.getbbox())


if __name__ == "__main__":
    im = build(); im.save(OUT / "rncv_wordmark.png")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); bg.convert("RGB").save(OUT / "rncv_wordmark_white.png")
    (OUT / "rncv_wordmark.svg").write_text(svg(), encoding="utf-8"); print(im.size)
    lk = lockup(); lk.save(OUT / "rncv_lockup.png")
    bg = Image.new("RGBA", (lk.width + 160, lk.height + 160), (255, 255, 255, 255)); bg.alpha_composite(lk, (80, 80)); bg.convert("RGB").save(OUT / "rncv_lockup_white.png"); print(lk.size)
