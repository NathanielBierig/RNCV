"""Pose-cue test for the "choke on" light (plan: reports/choke_light_posecue.md, written before running).
Reads saved skeletons data/attempt_clf/choke_light/pose/<clip>.npz and the cached CLIP features. LOCAL data only.
Harness functions are copied from choke_light_retest.py (not edited). Writes data/attempt_clf/choke_light/posecue_summary.json."""
import csv, collections, json, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SP = ROOT / "data/attempt_clf/choke_light"
CONF, NEAR_X = 0.3, 0.5

# ---------- frames (copied from choke_light_retest.py) ----------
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
        F.append(dict(clip=clip, t=t, file=i["file"], src="pos", path=str(d / i["file"]), kind=kind, back=bk.get(i["file"], 0), key=key, fight=rs[0]["fight_id"]))
    dn = ROOT / "data/crops_neg" / clip
    if (dn / "index.csv").exists():
        for i in csv.DictReader(open(dn / "index.csv")):
            F.append(dict(clip=clip, t=float(i["t"]), file=i["file"], src="neg", path=str(dn / i["file"]), kind="neg", back=int(i["back"]), key=None, fight=rs[0]["fight_id"]))
if "--partial" in sys.argv:   # smoke test only: drop clips whose pose file is not written yet
    F = [f for f in F if (SP / "pose" / f"{f['clip']}.npz").exists()]
z = np.load(SP / "feats_light.npz", allow_pickle=True)
order = {p: k for k, p in enumerate(z["p"])}
# only clips in the Part 3 CLIP cache; clips added later (e.g. the clean new-fight test) are never scored here
import re
TEST_CLIPS = set(re.findall(r"^\| `([^`]+)`", open(ROOT / "phase3_labels/NEW_TEST_FIGHTS.md", encoding="utf-8").read(), re.M))
assert TEST_CLIPS, "could not read the new-fight test list"
NEW_CLIPS = sorted({f["clip"] for f in F if f["path"] not in order or f["clip"] in TEST_CLIPS})
F = [f for f in F if f["clip"] not in NEW_CLIPS]
print("left out (new-fight test clips or not in the Part 3 cache):", NEW_CLIPS, flush=True)
N = len(F)
ix = np.array([order[f["path"]] for f in F])
X16, X16f = np.load(SP / "feats_b16.npy")[ix], np.load(SP / "feats_b16_flip.npy")[ix]
y = np.array([f["kind"] == "pos" for f in F]).astype(int)
kind = np.array([f["kind"] for f in F]); back = np.array([f["back"] for f in F])
fight = np.array([f["fight"] for f in F]); clip = np.array([f["clip"] for f in F]); t = np.array([f["t"] for f in F])
fights = sorted(set(fight))
clip_idx = {c: np.where(clip == c)[0][np.argsort(t[clip == c])] for c in sorted(set(clip))}
def grid_1s(ii):
    keep, last = [], -1e9
    for i in ii:
        if t[i] - last >= 0.9: keep.append(i); last = t[i]
    return np.array(keep, int)
GRID = {c: grid_1s(ii) for c, ii in clip_idx.items()}

# ---------- pose features ----------
def pt(k, j): return k[j, :2] if k[j, 2] > CONF else None
def seg_pt_dist(p, a, b):
    ab = b - a; L = float(ab @ ab)
    if L < 1e-9: return float(np.linalg.norm(p - a))
    s = min(1.0, max(0.0, float((p - a) @ ab) / L)); return float(np.linalg.norm(p - (a + s * ab)))
def torso(k):
    ls, rs, lh, rh = pt(k, 5), pt(k, 6), pt(k, 11), pt(k, 12)
    if ls is not None and rs is not None:
        ms = (ls + rs) / 2
        if lh is not None and rh is not None: return float(np.linalg.norm(ms - (lh + rh) / 2))
        return 1.5 * float(np.linalg.norm(ls - rs))
    return None
def neck_zone(k):
    ls, rs, nose = pt(k, 5), pt(k, 6), pt(k, 0)
    if ls is None or rs is None: return None
    ms = (ls + rs) / 2
    return (ms, nose if nose is not None else ms), nose
def ordered(ka, kb):
    """A = attacker candidate, B = defender -> dict of distances (torso lengths of B) or NaN"""
    out = dict(d_wrist_neck=np.nan, d_wrist2_neck=np.nan, d_elbow_neck=np.nan, d_forearm_neck=np.nan, d_wrist_nose=np.nan, conf=np.nan)
    tl = torso(kb); nz = neck_zone(kb)
    if tl is None or tl < 5 or nz is None: return out, False
    (a, b), nose = nz
    dw = [seg_pt_dist(pt(ka, j), a, b) / tl for j in (9, 10) if pt(ka, j) is not None]
    de = [seg_pt_dist(pt(ka, j), a, b) / tl for j in (7, 8) if pt(ka, j) is not None]
    fo = []
    for e, w in ((7, 9), (8, 10)):
        if pt(ka, e) is not None and pt(ka, w) is not None:
            pe, pw = pt(ka, e), pt(ka, w)
            fo.append(min(seg_pt_dist(pe + s * (pw - pe), a, b) for s in np.linspace(0, 1, 5)) / tl)
    if dw: out["d_wrist_neck"], out["d_wrist2_neck"] = min(dw), max(dw)
    if de: out["d_elbow_neck"] = min(de)
    if fo: out["d_forearm_neck"] = min(fo)
    if nose is not None:
        dn = [float(np.linalg.norm(pt(ka, j) - nose)) / tl for j in (9, 10) if pt(ka, j) is not None]
        if dn: out["d_wrist_nose"] = min(dn)
    out["conf"] = float(np.mean([ka[j, 2] for j in (7, 8, 9, 10)] + [kb[j, 2] for j in (0, 5, 6)]))
    return out, True
DIST = ["d_wrist_neck", "d_wrist2_neck", "d_elbow_neck", "d_forearm_neck", "d_wrist_nose"]
FEATN = DIST + ["conf", "n_fighters", "miss_arm", "miss_neck"]
def frame_feats(kps, nf):
    if nf < 2: return None
    best, bestv = None, np.inf
    for a, b in ((0, 1), (1, 0)):
        o, ok = ordered(kps[a], kps[b])
        v = min([x for x in (o["d_forearm_neck"], o["d_wrist_neck"]) if not np.isnan(x)], default=np.inf)
        if best is None or v < bestv: best, bestv = o, v
    return best
PF = np.zeros((N, len(FEATN)), np.float32); NEAR = np.zeros(N, int)
D = {}   # diagnostics
cache = {}
for c in clip_idx:
    p = SP / "pose" / f"{c}.npz"
    if not p.exists(): sys.exit(f"missing pose file {p}")
    zz = np.load(p, allow_pickle=True)
    cache[c] = {(s, f): j for j, (s, f) in enumerate(zip(zz["src"], zz["fname"]))}
    cache[c] = (cache[c], zz)
dg = collections.defaultdict(lambda: collections.Counter())
for i, f in enumerate(F):
    m, zz = cache[f["clip"]]
    j = m.get((f["src"], f["file"]))
    nf = int(zz["n_fighters"][j]) if j is not None and zz["found"][j] else 0
    kk = zz["kps"][j] if j is not None else None
    o = frame_feats(kk, nf) if nf == 2 else None
    d = dg[f["kind"]]; d["n"] += 1; d["two"] += nf == 2
    if o is None:
        PF[i] = [3, 3, 3, 3, 3, 0, nf, 1, 1]
        continue
    neck_ok = not np.isnan(o["d_wrist_neck"]) or not np.isnan(o["d_elbow_neck"]) or not np.isnan(o["d_forearm_neck"])
    arm_ok = not np.isnan(o["d_wrist_neck"])
    miss_arm = int(np.isnan(o["d_wrist_neck"]) and np.isnan(o["d_forearm_neck"]))
    miss_neck = int(np.isnan(o["conf"]))
    vals = [3.0 if np.isnan(o[k]) else min(3.0, o[k]) for k in DIST]
    PF[i] = vals + [0.0 if np.isnan(o["conf"]) else o["conf"], nf, miss_arm, miss_neck]
    d["neck_both"] += not miss_neck; d["wrist_conf"] += arm_ok
    d["both_wrists"] += (not np.isnan(o["d_wrist2_neck"]) and o["d_wrist2_neck"] <= 3 and np.sum([kk[a][j2, 2] > CONF for a in (0, 1) for j2 in (9, 10)]) >= 2)
    NEAR[i] = int(min(vals[3], vals[0]) <= NEAR_X and not miss_arm)
    d["near"] += NEAR[i]
# ---------- amendment 2026-12-08 (before scoring): poses were thinned (THIN in save_crop_poses.py) ----------
# Score only frames that were posed under the THIN rule (pos >= 0.9 s apart, neg >= 1.9 s apart, per clip and source,
# same rule applied to the clips saved before thinning). All variants, the CLIP reference included, use this subset.
THIN = {"pos": 0.9, "neg": 1.9}
POSED = np.zeros(N, bool)
for c, (m, zz) in cache.items():
    last = {"pos": -1e9, "neg": -1e9}; keep = set()
    for j in np.argsort(zz["t"], kind="stable"):
        s_ = str(zz["src"][j])
        if zz["t"][j] - last[s_] >= THIN[s_]: keep.add(j); last[s_] = zz["t"][j]
    for i in np.where(clip == c)[0]:
        j = m.get((F[i]["src"], F[i]["file"]))
        POSED[i] = j is not None and j in keep and bool(zz["found"][j])
FULL_N = N
dg = collections.defaultdict(lambda: collections.Counter())
for i in np.where(POSED)[0]:
    f = F[i]; d = dg[f["kind"]]; d["n"] += 1; d["two"] += PF[i, 6] == 2; d["neck_both"] += PF[i, 8] == 0
    d["wrist_conf"] += PF[i, 7] == 0; d["near"] += NEAR[i]; d["both_wrists"] += PF[i, 1] < 3
diag = {k: {m: round(v[m] / v["n"], 3) for m in ("two", "neck_both", "wrist_conf", "both_wrists", "near")} | {"n": v["n"]} for k, v in dg.items()}
print("DIAG (share of frames):", json.dumps(diag), flush=True)

GAP = 1.5   # max gap merged into one lit run (Part 3); set to 2.5 for the thinned subset (no-choke frames are 2 s apart)
def subset(mask):
    global F, N, y, kind, back, fight, clip, t, X16, X16f, PF, NEAR, clip_idx, GRID, fights
    ii = np.where(mask)[0]
    F = [F[i] for i in ii]; N = len(F)
    y, kind, back, fight, clip, t = y[ii], kind[ii], back[ii], fight[ii], clip[ii], t[ii]
    X16, X16f, PF, NEAR = X16[ii], X16f[ii], PF[ii], NEAR[ii]
    fights = sorted(set(fight))
    clip_idx = {c: np.where(clip == c)[0][np.argsort(t[clip == c])] for c in sorted(set(clip))}
    GRID = {c: grid_1s(ii_) for c, ii_ in clip_idx.items()}

# ---------- harness ----------
def fit_lr(Xtr, ytr, wtr=None):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((Xtr - mu) / sd, ytr, sample_weight=wtr)
    return lambda A: clf.decision_function((A - mu) / sd)

def clip_fit(tr):
    """CLIP LR (B-16, mirrored training) on rows tr; returns scorer averaging crop and its flip"""
    f = fit_lr(np.vstack([X16[tr], X16f[tr]]), np.concatenate([y[tr], y[tr]]))
    return lambda idx: (f(X16[idx]) + f(X16f[idx])) / 2

def folds_clip():
    S, Str = np.zeros(N), {}
    for g in fights:
        te, tr = fight == g, fight != g
        sc = clip_fit(tr); S[te] = sc(te); Str[g] = sc(np.ones(N, bool))
    return S, Str

def stacked(S_clip):
    """(c): LR on [CLIP score, pose features]; training CLIP scores are out-of-fold (5 fight-grouped inner folds)"""
    S, Str = np.zeros(N), {}
    for g in fights:
        te, tr = fight == g, fight != g
        trf = [f for f in fights if f != g]
        oof = np.zeros(N)
        for k in range(5):
            inner = np.isin(fight, trf[k::5])
            sc = clip_fit(tr & ~inner); oof[inner] = sc(inner)
        full = oof.copy(); full[te] = S_clip[te]
        Z = np.column_stack([full, PF])
        f = fit_lr(Z[tr], y[tr])
        S[te] = f(Z[te]); Str[g] = f(Z)
        print("stack fold", g, flush=True)
    return S, Str

def timeline(score, c, gate):
    ii = GRID[c]; tt = t[ii]; ss = score[ii]
    lo = np.searchsorted(tt, tt - 3, side="right"); hi = np.arange(1, len(tt) + 1)
    cs = np.concatenate([[0], np.cumsum(ss)]); sm = (cs[hi] - cs[lo]) / (hi - lo)
    bb = gate[ii]; cb = np.concatenate([[0], np.cumsum(bb)]); bk = ((cb[hi] - cb[lo]) > 0).astype(int)
    return ii, tt, sm, bk
def runs(tt, mask):
    out, cur = [], None
    for x, m in zip(tt, mask):
        if m and cur and x - cur[1] <= GAP: cur[1] = x
        elif m: cur = [x, x]; out.append(cur)
        else: cur = None
    return out
def evaluate(S, Str, use_gate=False, hyst=True, pct=30):
    fa, negmin, caught, natt = 0, 0.0, 0, 0
    for g in fights:
        trpos = []
        for c in GRID:
            if fight[GRID[c][0]] == g: continue
            ii, tt, sm, bk = timeline(Str[g], c, NEAR)
            trpos.append(sm[kind[ii] == "pos"])
        trpos = np.concatenate(trpos)
        on, off = np.percentile(trpos, pct), np.percentile(trpos, 10)
        for c in GRID:
            if fight[GRID[c][0]] != g: continue
            ii, tt, sm, bk = timeline(S, c, NEAR)
            lit = np.zeros(len(sm), bool); state = False
            for j, v in enumerate(sm):
                state = (v > on) if (not state or not hyst) else (v > off)
                lit[j] = state and (bk[j] == 1 if use_gate else True)
            isneg = kind[ii] == "neg"; negmin += isneg.sum() / 60
            for a, b in runs(tt, lit & isneg):
                if b - a >= 2: fa += 1
            for key in {F[i]["key"] for i in ii if kind[i] == "pos"}:
                m = np.array([F[i]["key"] == key for i in ii]); natt += 1
                caught += int(any(b - a >= 2 for a, b in runs(tt[m], lit[m])))
    return dict(fa_min=fa / negmin, caught=caught / natt, n_att=natt, neg_min=negmin)
def aucs(S):
    def a(m): mm = (y == 1) | m; return float(roc_auc_score(y[mm], S[mm]))
    return dict(auc=a(kind != "pos"), hard=a((kind == "pre") | ((kind == "neg") & (back == 1))))

res = {"diag": diag}
def run(name, S, Str, **kw):
    r = aucs(S); r.update(evaluate(S, Str, **kw))
    r["tradeoff"] = {p: evaluate(S, Str, pct=p, **kw) for p in (50, 10)}
    res[name] = r
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "tradeoff"},
          {p: (round(v["fa_min"], 2), round(v["caught"], 2)) for p, v in r["tradeoff"].items()}, flush=True)
    json.dump(res, open(SP / ("posecue_partial.json" if "--partial" in sys.argv else "posecue_summary.json"), "w"), indent=1)

Sc0, Strc0 = folds_clip()
run("b0 CLIP alone, all frames (Part 3 reproduction)", Sc0, Strc0)
subset(POSED); GAP = 2.5
print("posed subset:", {k: int((kind == k).sum()) for k in ("pos", "pre", "neg")}, flush=True)
near_score = -np.minimum(PF[:, 3], PF[:, 0])
run("a1 pose rule alone", near_score, {g: near_score for g in fights})
Sp, Strp = np.zeros(N), {}
for g in fights:
    te, tr = fight == g, fight != g
    f = fit_lr(PF[tr], y[tr]); Sp[te] = f(PF[te]); Strp[g] = f(PF)
run("a2 pose LR alone", Sp, Strp)
Sc, Strc = folds_clip()
run("b CLIP alone", Sc, Strc)
run("d CLIP + near gate", Sc, Strc, use_gate=True)
Ss, Strs = stacked(Sc)
run("c CLIP + pose stacked", Ss, Strs)
