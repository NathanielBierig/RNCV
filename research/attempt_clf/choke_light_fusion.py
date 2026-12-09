"""Choke-on light fused with the attempt detector (reports/choke_light_fusion.md). Copies the Part 3 harness of
choke_light_retest.py (not imported: that file runs its variants at import and writes retest_summary.json).
Reads cached CLIP features (data/attempt_clf/choke_light/), crop indexes (data/crops*/), detector caches
(data/mvp/<clip>_det.npz) and detector features (data/attempt_clf/feats_crop.npz, clips_crop/). All local only.

    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/choke_light_fusion.py
"""
import csv, collections, json, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SP = ROOT / "data/attempt_clf/choke_light"

# ---------------- frames (copied from choke_light_retest.py) ----------------
rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["sub_type"] == "rnc"]
allrows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
by = collections.defaultdict(list)
for r in rows: by[r["video_url"]].append(r)
spans_all = collections.defaultdict(list)
for r in allrows: spans_all[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))

F = []
for clip, rs in sorted(by.items()):
    d = ROOT / "data/crops" / clip
    if not (d / "index.csv").exists(): continue
    bk = {}
    bf = ROOT / "data/crops_back" / f"{clip}.csv"
    if bf.exists():
        for i in csv.DictReader(open(bf)): bk[i["file"]] = int(i["back"])
    sp = [(float(r["video_time_start"]), float(r["video_time_end"])) for r in rs]
    for i in csv.DictReader(open(d / "index.csv")):
        t = float(i["t"])
        ins = [k for k, (a, b) in enumerate(sp) if a <= t <= b]
        if ins: kind, key = "pos", (clip, ins[0])
        elif any(a - 2 <= t < a for a, b in sp) and not any(a <= t <= b for a, b in spans_all[clip]): kind, key = "pre", None
        else: continue
        F.append(dict(clip=clip, t=t, path=str(d / i["file"]), kind=kind, back=bk.get(i["file"], 0), key=key, fight=rs[0]["fight_id"]))
    dn = ROOT / "data/crops_neg" / clip
    if (dn / "index.csv").exists():
        for i in csv.DictReader(open(dn / "index.csv")):
            F.append(dict(clip=clip, t=float(i["t"]), path=str(dn / i["file"]), kind="neg", back=int(i["back"]), key=None, fight=rs[0]["fight_id"]))
N = len(F)
z = np.load(SP / "feats_light.npz", allow_pickle=True)
order = {p: k for k, p in enumerate(z["p"])}
ix = np.array([order[f["path"]] for f in F])
FE = {"b16": np.load(SP / "feats_b16.npy")[ix], "b16_flip": np.load(SP / "feats_b16_flip.npy")[ix]}
y = np.array([f["kind"] == "pos" for f in F]).astype(int)
kind = np.array([f["kind"] for f in F]); back = np.array([f["back"] for f in F])
fight = np.array([f["fight"] for f in F]); clip = np.array([f["clip"] for f in F]); t = np.array([f["t"] for f in F])
KEY = np.array([str(f["key"]) for f in F])
fights = sorted(set(fight))
print(N, "frames,", len(fights), "fights", {k: int((kind == k).sum()) for k in ("pos", "pre", "neg")}, flush=True)

# ---------------- detector scores ----------------
sys.path.insert(0, str(ROOT / "research/attempt_clf"))
sys.argv.append("--crop")
import detector_v2 as d2  # noqa: E402
DX, Dy, Dfight, Dclip, _ = d2.load_features("_crop")
Dnames = list(np.load(ROOT / "data/attempt_clf/feats_crop.npz")["names"])
DXc = d2.add_context(DX, Dclip)

det_c = np.full(N, np.nan)       # cached score (centred ~2 s average)
det_p = np.full(N, np.nan)       # past-only: raw probability, trailing 5-frame mean
check = {}
def to_frames(dt, dp, tt):
    """nearest detector time if within 0.5 s, else linear interpolation; NaN if > 0.5 s outside the range"""
    k = np.clip(np.searchsorted(dt, tt), 1, len(dt) - 1)
    near = np.where(np.abs(dt[k - 1] - tt) <= np.abs(dt[k] - tt), k - 1, k)
    out = np.where(np.abs(dt[near] - tt) <= 0.5, dp[near], np.interp(tt, dt, dp))
    out[(tt < dt[0] - 0.5) | (tt > dt[-1] + 0.5)] = np.nan
    return out
for c in sorted(set(clip)):
    m = clip == c
    g = fight[m][0]
    di = Dnames.index(c)
    assert set(Dfight[Dclip == di]) == {g}, (c, set(Dfight[Dclip == di]), g)   # same fight id as the harness
    cache = np.load(ROOT / "data/mvp" / f"{Path(c).stem}_det.npz")
    # re-fit the LOFO detector exactly as tools/mvp/detector_live.py does, to verify the cache and get raw scores
    tr = Dfight != g
    clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(DXc[tr], Dy[tr])
    cc = np.load(ROOT / "data/attempt_clf/clips_crop" / f"{c}.npz")
    raw = clf.predict_proba(d2.add_context(cc["X"], np.zeros(len(cc["t"]), int)))[:, 1]
    cen = np.convolve(raw, np.ones(5) / 5, mode="same")
    check[c] = float(np.abs(cen - cache["p"]).max()) if len(cen) == len(cache["p"]) else float("nan")
    cs = np.concatenate([[0], np.cumsum(raw)]); hi = np.arange(1, len(raw) + 1); lo = np.maximum(0, hi - 5)
    past = (cs[hi] - cs[lo]) / (hi - lo)
    det_c[m] = to_frames(cache["t"], cache["p"], t[m])
    det_p[m] = to_frames(cc["t"], past, t[m])
    print(f"  detector {c}: max |refit - cache| = {check[c]:.2e}", flush=True)
assert all(v < 1e-6 for v in check.values()), check
SUB = ~np.isnan(det_c)
print("dropped (outside detector range):", {k: int(((kind == k) & ~SUB).sum()) for k in ("pos", "pre", "neg")}, flush=True)

# ---------------- CLIP score (Part 3 best: b16 + mirrored) ----------------
def lofo():
    X = FE["b16"]; Xf = FE["b16_flip"]
    S = np.zeros(N); Str = {}
    for g in fights:
        te = fight == g; tr = ~te
        Xtr = np.vstack([X[tr], Xf[tr]]); ytr = np.concatenate([y[tr], y[tr]])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((Xtr - mu) / sd, ytr)
        f = lambda A: clf.decision_function((A - mu) / sd)
        full = (f(X) + f(Xf)) / 2
        S[te] = full[te]; Str[g] = full
    return S, Str
S, Str = lofo()

# ---------------- light harness ----------------
def grid_1s(ii):
    keep, last = [], -1e9
    for i in ii:
        if t[i] - last >= 0.9: keep.append(i); last = t[i]
    return np.array(keep, int)
def make_grid(use):
    G = {}
    for c in sorted(set(clip)):
        ii = np.where((clip == c) & use)[0]
        if len(ii): G[c] = grid_1s(ii[np.argsort(t[ii])])
    return G
GRID_ALL, GRID_SUB = make_grid(np.ones(N, bool)), make_grid(SUB)

def smooth(score, ii):
    tt = t[ii]; ss = score[ii]
    lo = np.searchsorted(tt, tt - 3, side="right"); hi = np.arange(1, len(tt) + 1)
    cs = np.concatenate([[0], np.cumsum(ss)])
    return tt, (cs[hi] - cs[lo]) / (hi - lo)

def hyst(sm, on, off):
    lit = np.zeros(len(sm), bool); state = False
    for j, v in enumerate(sm):
        state = (v > on) if not state else (v > off); lit[j] = state
    return lit

def runs(tt, mask):
    out, cur = [], None
    for x, m in zip(tt, mask):
        if m and cur and x - cur[1] <= 1.5: cur[1] = x
        elif m: cur = [x, x]; out.append(cur)
        else: cur = None
    return out

def cutoffs(arr, g, grid, pct):
    tp = np.concatenate([smooth(arr, ii)[1][kind[ii] == "pos"] for c, ii in grid.items() if fight[ii[0]] != g])
    return np.percentile(tp, pct), np.percentile(tp, 10)

def evaluate(test_of, cut_of, grid, pct=30):
    """test_of(g) -> list of full-length score arrays used on test fight g (one array = normal light; two = 'both on');
    cut_of(g) -> matching arrays whose training-fight values set the cutoffs."""
    fa, negmin, caught, natt = 0, 0.0, 0, 0
    for g in fights:
        tests, cuts = test_of(g), cut_of(g)
        cuts_g = [cutoffs(a, g, grid, pct) for a in cuts]
        for c, ii in grid.items():
            if fight[ii[0]] != g: continue
            lit = None
            for a, (on, off) in zip(tests, cuts_g):
                tt, sm = smooth(a, ii); l = hyst(sm, on, off)
                lit = l if lit is None else (lit & l)
            isneg = kind[ii] == "neg"
            negmin += isneg.sum() / 60
            fa += sum(1 for a, b in runs(tt, lit & isneg) if b - a >= 2)
            for key in sorted(set(KEY[ii][kind[ii] == "pos"])):
                m = KEY[ii] == key
                natt += 1
                caught += int(any(b - a >= 2 for a, b in runs(tt[m], lit[m])))
    return dict(fa_min=fa / negmin, caught=caught / natt, n_att=natt, neg_min=negmin)

def aucs(score, use):
    def a(m): mm = use & ((y == 1) | m); return float(roc_auc_score(y[mm], score[mm]))
    return dict(auc=a(kind != "pos"), hard=a((kind == "pre") | ((kind == "neg") & (back == 1))))

# ---------------- fused scores, fitted per test fight on the other fights' out-of-fold scores ----------------
def rank_fit(x, trm):
    srt = np.sort(x[trm]); return lambda v: np.searchsorted(srt, v, side="right") / len(srt)

FUSE = {}
def fused(g, det, how):
    k = (g, how, id(det))
    if k in FUSE: return FUSE[k]
    trm = SUB & (fight != g)
    d0 = np.nan_to_num(det)
    if how == "rank":
        out = (rank_fit(S, trm)(S) + rank_fit(d0, trm)(d0)) / 2
    elif how == "lr":
        A = np.c_[S, d0]; mu, sd = A[trm].mean(0), A[trm].std(0)
        lr = LogisticRegression(class_weight="balanced", max_iter=3000).fit((A[trm] - mu) / sd, y[trm])
        out = lr.decision_function((A - mu) / sd)
        FUSE[(g, how, id(det), "coef")] = (lr.coef_[0] / 1).tolist()
    elif how == "minrank":
        out = np.minimum(rank_fit(S, trm)(S), rank_fit(d0, trm)(d0))
    FUSE[k] = out
    return out

def pooled(how, det):
    out = np.zeros(N)
    for g in fights:
        m = fight == g; out[m] = fused(g, det, how)[m]
    return out

det_cz, det_pz = np.nan_to_num(det_c), np.nan_to_num(det_p)
V = collections.OrderedDict()
V["0. Reference check (Part 3 rules, all frames)"] = (S, lambda g: [S], lambda g: [Str[g]], GRID_ALL, np.ones(N, bool))
V["a0. CLIP alone, Part 3 in-sample cutoffs, subset"] = (S, lambda g: [S], lambda g: [Str[g]], GRID_SUB, SUB)
V["a. CLIP alone (reference)"] = (S, lambda g: [S], lambda g: [S], GRID_SUB, SUB)
V["b. Detector alone"] = (det_cz, lambda g: [det_cz], lambda g: [det_cz], GRID_SUB, SUB)
V["c. Average of ranks"] = (pooled("rank", det_c), lambda g: [fused(g, det_c, "rank")], lambda g: [fused(g, det_c, "rank")], GRID_SUB, SUB)
V["d. Logistic regression"] = (pooled("lr", det_c), lambda g: [fused(g, det_c, "lr")], lambda g: [fused(g, det_c, "lr")], GRID_SUB, SUB)
V["e. Both on"] = (pooled("minrank", det_c), lambda g: [S, det_cz], lambda g: [S, det_cz], GRID_SUB, SUB)
V["sens. b, past-only detector"] = (det_pz, lambda g: [det_pz], lambda g: [det_pz], GRID_SUB, SUB)
V["sens. d, past-only detector"] = (pooled("lr", det_p), lambda g: [fused(g, det_p, "lr")], lambda g: [fused(g, det_p, "lr")], GRID_SUB, SUB)

res = {}
for nm, (score, test_of, cut_of, grid, use) in V.items():
    r = aucs(score, use); r.update(evaluate(test_of, cut_of, grid))
    r["at90"] = evaluate(test_of, cut_of, grid, pct=10)
    r["at50"] = evaluate(test_of, cut_of, grid, pct=50)   # added after the first results: Part 3's own 50% level
    res[nm] = r
    print(f"{nm:52s} AUC {r['auc']:.3f} hard {r['hard']:.3f} FA/min {r['fa_min']:.2f} caught {r['caught']:.2f} "
          f"(n_att {r['n_att']}, neg min {r['neg_min']:.1f}) | at90: {r['at90']['fa_min']:.2f}, {r['at90']['caught']:.2f} | at50: {r['at50']['fa_min']:.2f}, {r['at50']['caught']:.2f}", flush=True)
coefs = np.array([v for k, v in FUSE.items() if len(k) == 4 and k[2] == id(det_c)])
print("LR weights [CLIP, detector] (standardized), mean over folds:", coefs.mean(0).round(3), "min", coefs.min(0).round(3), "max", coefs.max(0).round(3))
res["_lr_coef_mean"] = coefs.mean(0).tolist()
res["_dropped"] = {k: int(((kind == k) & ~SUB).sum()) for k in ("pos", "pre", "neg")}
res["_detector_cache_check_maxdiff"] = max(check.values())
json.dump(res, open(SP / "fusion_summary.json", "w"), indent=1)
