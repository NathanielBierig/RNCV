"""RNCV logo: SVG + PNG (white and transparent). python -I tools/mvp/assets/make_logo.py"""
from pathlib import Path
from PIL import Image, ImageDraw
import math

OUT = Path(__file__).resolve().parent
INK, RED = (14, 14, 16), (200, 16, 46)
LETTERS = {
 "R": ([(0,0),(58,0),(72,14),(72,46),(62,56),(74,100),(46,100),(37,62),(26,62),(26,100),(0,100)], [[(26,20),(46,20),(46,42),(26,42)]], 74),
 "N": ([(0,0),(26,0),(52,56),(52,0),(78,0),(78,100),(52,100),(26,44),(26,100),(0,100)], [], 78),
 "C": ([(14,0),(72,0),(72,26),(36,26),(26,36),(26,64),(36,74),(72,74),(72,100),(14,100),(0,86),(0,14)], [], 72),
 "V": ([(0,0),(27,0),(40,62),(53,0),(80,0),(54,100),(26,100)], [], 80),
}
GAP, SKEW, PAD = 15, math.tan(math.radians(10)), 40

def layout():
    x, polys = 0, []
    for ch in "RNCV":
        o, holes, w = LETTERS[ch]
        polys.append(([(px + x, py) for px, py in o], [[(px + x, py) for px, py in h] for h in holes]))
        x += w + GAP
    return polys, x - GAP

def sk(p):  # italic shear about the baseline, y grows downward
    return (p[0] + (100 - p[1]) * SKEW, p[1])

def bar(width):  # red bar under the wordmark, same slant
    return [sk(p) for p in [(0, 114), (width, 114), (width, 128), (0, 128)]]

def svg():
    polys, w = layout()
    d = ""
    for o, holes in polys:
        for ring in [o] + holes:
            pts = [sk(p) for p in ring]
            d += "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z "
    b = bar(w)
    bd = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in b) + " Z"
    W, H = w + 100 * SKEW + 2 * PAD, 128 + 2 * PAD
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-PAD} {-PAD} {W:.0f} {H}" role="img" aria-label="RNCV">'
            f'<path fill="#0e0e10" fill-rule="evenodd" d="{d}"/><path fill="#c8102e" d="{bd}"/></svg>')

def png(scale, bg):
    polys, w = layout()
    S = 4
    W, H = int((w + 100 * SKEW + 2 * PAD) * scale), int((128 + 2 * PAD) * scale)
    im = Image.new("RGBA", (W * S, H * S), bg)
    dr = ImageDraw.Draw(im)
    t = lambda p: ((sk(p)[0] + PAD) * scale * S, (sk(p)[1] + PAD) * scale * S)
    for o, holes in polys:
        dr.polygon([t(p) for p in o], fill=INK)
        for h in holes:
            dr.polygon([t(p) for p in h], fill=bg)
    dr.polygon([t(p) for p in sk_list(bar(w), undo=True)], fill=RED)
    return im.resize((W, H), Image.LANCZOS)

def sk_list(pts, undo=False):  # bar() is already sheared; t() shears again, so undo one shear
    return [(x - (100 - y) * SKEW, y) for x, y in pts]

if __name__ == "__main__":
    (OUT / "rncv_logo.svg").write_text(svg(), encoding="utf-8")
    png(6, (255, 255, 255, 255)).save(OUT / "rncv_logo_white.png")
    png(6, (0, 0, 0, 0)).save(OUT / "rncv_logo_clear.png")
    print("ok")
