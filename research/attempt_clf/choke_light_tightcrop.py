"""Tighter-crop test for the choke-on light (reports/choke_light_tightcrop.md). Same harness as choke_light_retest.py
(copied functions; that file is not edited). Computes ViT-B-16 features (normal + mirrored) for the tight crops
(data/crops_tight/<A|B>/...), then scores old / A / B on exactly the same frames. LOCAL ONLY.

    python -I research/attempt_clf/choke_light_tightcrop.py      # run in the 'clip' venv
"""
import csv, collections, json, re, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SP = ROOT / "data/attempt_clf/choke_light"
TIGHT = ROOT / "data/crops_tight"

def new_test_clips():
    """clips reserved for the clean new-fight test (phase3_labels/NEW_TEST_FIGHTS.md): never scored here"""
    txt = open(ROOT / "phase3_labels/NEW_TEST_FIGHTS.md", encoding="utf-8").read()
    return set(re.findall(r"`([^`]+\.(?:mp4|webm))`", txt))
NEWTEST = new_test_clips()

rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["sub_type"] == "rnc"]
allrows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
by = collections.defaultdict(list)
for r in rows:
    if r["video_url"] not in NEWTEST: by[r["video_url"]].append(r)
spans_all = collections.defaultdict(list)
for r in allrows: spans_all[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))

# frames: identical rule to choke_light_retest.py; keep the crop file name to map to the tight variants
F = []
for clip_, rs in sorted(by.items()):
    d = ROOT / "data/crops" / clip_
    if not (d / "index.csv").exists(): continue
    bk = {}
    bf = ROOT / "data/crops_back" / f"{clip_}.csv"
    if bf.exists():
        for i in csv.DictReader(open(bf)): bk[i["file"]] = int(i["back"])
    sp = [(float(r["video_time_start"]), float(r["video_time_end"])) for r in rs]
    for i in csv.DictReader(open(d / "index.csv")):
        t_ = float(i["t"])
        ins = [k for k, (a, b) in enumerate(sp) if a <= t_ <= b]
        if ins: kind_, key = "pos", (clip_, ins[0])
        elif any(a - 2 <= t_ < a for a, b in sp) and not any(a <= t_ <= b for a, b in spans_all[clip_]): kind_, key = "pre", None
        else: continue
        F.append(dict(clip=clip_, t=t_, path=str(d / i["file"]), fn=i["file"], src="pos", kind=kind_, back=bk.get(i["file"], 0), key=key, fight=rs[0]["fight_id"]))
    dn = ROOT / "data/crops_neg" / clip_
    if (dn / "index.csv").exists():
        for i in csv.DictReader(open(dn / "index.csv")):
            F.append(dict(clip=clip_, t=float(i["t"]), path=str(dn / i["file"]), fn=i["file"], src="neg", kind="neg", back=int(i["back"]), key=None, fight=rs[0]["fight_id"]))
VARS = ["A", "B"]
tpath = lambda f, v: TIGHT / v / f["clip"] / f["fn"]
# frames missing in any variant are dropped from all (counted)
fb_flag = {v: {} for v in VARS}
for v in VARS:
    for c in {f["clip"] for f in F}:
        ix = TIGHT / v / c / "index.csv"
        if ix.exists():
            for i in csv.DictReader(open(ix)): fb_flag[v][(c, i["file"], i["kind"])] = int(i["fallback"])
n0 = len(F)
F = [f for f in F if all((f["clip"], f["fn"], f["src"]) in fb_flag[v] for v in VARS)]
print("frames", n0, "-> kept", len(F), "dropped (missing in a variant):", n0 - len(F), flush=True)
print("fallback (old crop reused) share:", {v: round(float(np.mean([fb_flag[v][(f['clip'], f['fn'], f['src'])] for f in F])), 4) for v in VARS}, flush=True)
N = len(F)

def encode(v):
    """ViT-B-16 normal + mirrored features for the tight crops of the kept frames (each pass cached on its own)"""
    keys = [str(tpath(f, v)) for f in F]
    kf = SP / f"feats_tight{v}_keys.json"
    if not (kf.exists() and json.load(open(kf)) == keys):
        for nm in ("b16", "b16_flip"): (SP / f"feats_tight{v}_{nm}.npy").unlink(missing_ok=True)
        json.dump(keys, open(kf, "w"))
    out, model = [], None
    for flip in (False, True):
        fo = SP / f"feats_tight{v}_{'b16_flip' if flip else 'b16'}.npy"
        if fo.exists():
            out.append(np.load(fo)); continue
        if model is None:
            import torch, open_clip
            from PIL import Image, ImageOps
            model, _, prep = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k"); model.eval()
        X = []
        with torch.no_grad():
            for b in range(0, N, 64):
                ims = []
                for p in keys[b:b + 64]:
                    im = Image.open(p).convert("RGB")
                    ims.append(prep(ImageOps.mirror(im) if flip else im))
                e = model.encode_image(torch.stack(ims)); X.append((e / e.norm(dim=-1, keepdim=True)).numpy())
                if b % 3200 == 0: print(v, "flip" if flip else "norm", b, N, flush=True)
        out.append(np.concatenate(X)); np.save(fo, out[-1])
    return out

z = np.load(SP / "feats_light.npz", allow_pickle=True)
order = {p: k for k, p in enumerate(z["p"])}
n1 = len(F)
F = [f for f in F if f["path"] in order]     # frames without Part 3 (old crop) features are dropped from all, counted
print("dropped (no old-crop features):", n1 - len(F), flush=True)
N = len(F)
ix = np.array([order[f["path"]] for f in F])
FE = {"old": (np.load(SP / "feats_b16.npy")[ix], np.load(SP / "feats_b16_flip.npy")[ix])}
for v in VARS: FE[v] = encode(v)

y = np.array([f["kind"] == "pos" for f in F]).astype(int)
kind = np.array([f["kind"] for f in F]); back = np.array([f["back"] for f in F])
fight = np.array([f["fight"] for f in F]); clip = np.array([f["clip"] for f in F]); t = np.array([f["t"] for f in F])
fights = sorted(set(fight))
print({k: int((kind == k).sum()) for k in ("pos", "pre", "neg")}, flush=True)
clip_idx = {c: np.where(clip == c)[0][np.argsort(t[clip == c])] for c in sorted(set(clip))}
def grid_1s(ii):
    keep, last = [], -1e9
    for i in ii:
        if t[i] - last >= 0.9: keep.append(i); last = t[i]
    return np.array(keep, int)
GRID = {c: grid_1s(ii) for c, ii in clip_idx.items()}

def lofo(X, Xf, flip):
    S = np.zeros(N); Str = {}
    for g in fights:
        te = fight == g; tr = ~te
        Xtr, ytr = X[tr], y[tr]
        if flip: Xtr = np.vstack([X[tr], Xf[tr]]); ytr = np.concatenate([y[tr], y[tr]])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((Xtr - mu) / sd, ytr)
        f = lambda A: clf.decision_function((A - mu) / sd)
        if flip: S[te] = (f(X[te]) + f(Xf[te])) / 2; full = (f(X) + f(Xf)) / 2
        else: S[te] = f(X[te]); full = f(X)
        Str[g] = full
    return S, Str

def timeline(score, c):
    ii = GRID[c]; tt = t[ii]; ss = score[ii]
    lo = np.searchsorted(tt, tt - 3, side="right"); hi = np.arange(1, len(tt) + 1)
    cs = np.concatenate([[0], np.cumsum(ss)]); sm = (cs[hi] - cs[lo]) / (hi - lo)
    return ii, tt, sm

def lit_series(sm, on, off, hyst):
    lit = np.zeros(len(sm), bool); state = False
    for j, v in enumerate(sm):
        state = ((v > on) if not state else (v > off)) if hyst else v > on
        lit[j] = state
    return lit

GAP = 2.5   # Part 3 used 1.5 s; no-choke frames are now ~2 s apart after the reduced pose pass (same rule for all crops)
def runs(tt, mask):
    out, cur = [], None
    for x, m in zip(tt, mask):
        if m and cur and x - cur[1] <= GAP: cur[1] = x
        elif m: cur = [x, x]; out.append(cur)
        else: cur = None
    return out

def evaluate(S, Str, hyst, min2, pct=30):
    fa, negmin, caught, natt = 0, 0.0, 0, 0
    for g in fights:
        trpos = []
        for c in GRID:
            if fight[GRID[c][0]] == g: continue
            ii, tt, sm = timeline(Str[g], c); trpos.append(sm[kind[ii] == "pos"])
        trpos = np.concatenate(trpos)
        on, off = np.percentile(trpos, pct), np.percentile(trpos, 10)
        for c in GRID:
            if fight[GRID[c][0]] != g: continue
            ii, tt, sm = timeline(S, c)
            lit = lit_series(sm, on, off, hyst)
            isneg = kind[ii] == "neg"; negmin += isneg.sum() / 60
            for a, b in runs(tt, lit & isneg):
                if min2 and b - a < 2: continue
                fa += 1
            for key in {F[i]["key"] for i in ii if kind[i] == "pos"}:
                m = np.array([F[i]["key"] == key for i in ii]); natt += 1
                caught += int(any(b - a >= 2 for a, b in runs(tt[m], lit[m])))
    return dict(fa_min=fa / negmin, caught=caught / natt, n_att=natt, neg_min=negmin)

def aucs(S):
    def a(m): mm = (y == 1) | m; return float(roc_auc_score(y[mm], S[mm]))
    return dict(auc=a(kind != "pos"), hard=a((kind == "pre") | ((kind == "neg") & (back == 1))),
                standing_auc=None)

res = {}
CFGS = {"plain (B-16, no extras)": dict(flip=0, hyst=0, min2=0),
        "mirrored + 2 cutoffs + 2-s min (reference combo)": dict(flip=1, hyst=1, min2=1)}
for crop in ["old"] + VARS:
    X, Xf = FE[crop]
    cache = {}
    for nm, cfg in CFGS.items():
        if cfg["flip"] not in cache: cache[cfg["flip"]] = lofo(X, Xf, cfg["flip"])
        S, Str = cache[cfg["flip"]]
        r = aucs(S); r.update(evaluate(S, Str, cfg["hyst"], cfg["min2"]))
        r["tradeoff"] = {p: evaluate(S, Str, cfg["hyst"], cfg["min2"], pct=p) for p in (50, 10)}
        # AUC split by type of negative (back-flagged vs not), to see where a tighter crop helps
        for lab, m in (("back_neg", (kind == "neg") & (back == 1)), ("nonback_neg", (kind == "neg") & (back == 0)), ("pre", kind == "pre")):
            mm = (y == 1) | m; r["auc_" + lab] = float(roc_auc_score(y[mm], S[mm]))
        res[f"{crop} | {nm}"] = r
        print(crop, "|", nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "tradeoff"},
              {p: (round(v["fa_min"], 2), round(v["caught"], 2)) for p, v in r["tradeoff"].items()}, flush=True)
json.dump(res, open(SP / "tightcrop_summary.json", "w"), indent=1)
