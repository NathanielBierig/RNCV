"""Logo variants for review. python -I tools/mvp/assets/make_variants.py"""
from PIL import Image, ImageDraw
import make_logo as m

def render(colors, xscale=1.0, bar=True, scale=3, bg=(255, 255, 255, 255)):
    polys, w = m.layout()
    S, W = 4, None
    W = int((w * xscale + 100 * m.SKEW + 2 * m.PAD) * scale); H = int((128 + 2 * m.PAD) * scale)
    im = Image.new("RGBA", (W * S, H * S), bg); dr = ImageDraw.Draw(im)
    t = lambda p: ((m.sk((p[0] * xscale, p[1]))[0] + m.PAD) * scale * S, (p[1] + m.PAD) * scale * S)
    for i, (o, holes) in enumerate(polys):
        dr.polygon([t(p) for p in o], fill=colors[i])
        for h in holes: dr.polygon([t(p) for p in h], fill=bg)
    if bar:
        b = [(0, 114), (w, 114), (w, 128), (0, 128)]
        dr.polygon([t(p) for p in b], fill=m.RED)
    return im.resize((W, H), Image.LANCZOS)

I, R = m.INK, m.RED
vs = {"A_all_red": render([R] * 4, bar=False),
      "B_red_V": render([I, I, I, R], bar=False),
      "C_wide_black_bar": render([I] * 4, xscale=1.3, bar=True)}
for k, v in vs.items(): v.save(m.OUT / f"variant_{k}.png")
# C: tighter, bigger bar on top-left slash -> replace with wide version below
sheet = Image.new("RGB", (max(v.width for v in vs.values()), sum(v.height for v in vs.values())), "white")
y = 0
for v in vs.values(): sheet.paste(v, (0, y)); y += v.height
sheet.save(m.OUT / "variants_sheet.png"); print(sheet.size)
