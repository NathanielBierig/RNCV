"""Choke-on light re-test harness (reports/clip_choke_start.md, Part 3). Reads cached CLIP features of the neck crops
from data/attempt_clf/choke_light/ (local only). Leave-one-fight-out; prints AUC, hard AUC, false alarms/min, attempts caught."""
import csv, collections, json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SP = ROOT / "data/attempt_clf/choke_light"  # cached CLIP features (LOCAL ONLY, git-ignored)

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
FE = {"b32": z["X"][ix], "b32_flip": np.load(SP / "feats_b32_flip.npy")[ix],
      "b16": np.load(SP / "feats_b16.npy")[ix], "b16_flip": np.load(SP / "feats_b16_flip.npy")[ix]}
y = np.array([f["kind"] == "pos" for f in F]).astype(int)
kind = np.array([f["kind"] for f in F]); back = np.array([f["back"] for f in F])
fight = np.array([f["fight"] for f in F]); clip = np.array([f["clip"] for f in F]); t = np.array([f["t"] for f in F])
fights = sorted(set(fight))
print({k: int((kind == k).sum()) for k in ("pos", "pre", "neg")}, "back flags pos/pre/neg:",
      [float(back[kind == k].mean()) for k in ("pos", "pre", "neg")], flush=True)

# per-clip sorted order and the 1-s grid
clip_idx = {c: np.where(clip == c)[0][np.argsort(t[clip == c])] for c in sorted(set(clip))}
def grid_1s(ii):
    """thin to ~1 frame per second: keep a frame if >= 0.9 s after the last kept one"""
    keep, last = [], -1e9
    for i in ii:
        if t[i] - last >= 0.9: keep.append(i); last = t[i]
    return np.array(keep, int)
GRID = {c: grid_1s(ii) for c, ii in clip_idx.items()}

def memory(X):
    """this frame + frames ~1 s and ~2 s earlier in the same clip (nearest within 0.3 s; else this frame)"""
    out = np.zeros((N, X.shape[1] * 3), np.float32)
    for c, ii in clip_idx.items():
        tt = t[ii]
        for j, i in enumerate(ii):
            parts = [X[i]]
            for lag in (1.0, 2.0):
                k = np.searchsorted(tt, t[i] - lag); best = None
                for kk in (k - 1, k):
                    if 0 <= kk < len(ii) and abs(tt[kk] - (t[i] - lag)) <= 0.3: best = ii[kk]
                parts.append(X[best] if best is not None else X[i])
            out[i] = np.concatenate(parts)
    return out

def lofo(cfg):
    base = cfg.get("feat", "b32")
    X = FE[base]; Xf = FE[base + "_flip"]
    if cfg.get("mem"):
        X, Xf = memory(X), memory(Xf)
    w = np.ones(N)
    if cfg.get("hard"):
        w[(kind == "pre") | ((kind == "neg") & (back == 1))] = 3.0
    S = np.zeros(N); Str = {}
    for g in fights:
        te = fight == g; tr = ~te
        Xtr, ytr, wtr = X[tr], y[tr], w[tr]
        if cfg.get("flip"):
            Xtr = np.vstack([X[tr], Xf[tr]]); ytr = np.concatenate([y[tr], y[tr]]); wtr = np.concatenate([w[tr], w[tr]])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((Xtr - mu) / sd, ytr, sample_weight=wtr)
        f = lambda A: clf.decision_function((A - mu) / sd)
        if cfg.get("flip"):
            S[te] = (f(X[te]) + f(Xf[te])) / 2; full = (f(X) + f(Xf)) / 2
        else:
            S[te] = f(X[te]); full = f(X)
        Str[g] = full          # in-sample scores, used only on training fights to set the cutoff
    return S, Str

def timeline(score, c, rel):
    ii = GRID[c]; tt = t[ii]; ss = score[ii]
    if rel:   # minus the median of this clip's earlier scores (past only)
        ss = np.array([ss[j] - np.median(ss[:max(j, 1)]) for j in range(len(ss))])
    lo = np.searchsorted(tt, tt - 3, side="right"); hi = np.arange(1, len(tt) + 1)
    cs = np.concatenate([[0], np.cumsum(ss)]); sm = (cs[hi] - cs[lo]) / (hi - lo)
    bb = back[ii]; cb = np.concatenate([[0], np.cumsum(bb)]); bk = ((cb[hi] - cb[lo]) > 0).astype(int)
    return ii, tt, sm, bk

def lit_series(sm, bk, on, off, cfg):
    lit = np.zeros(len(sm), bool); state = False
    for j, v in enumerate(sm):
        if cfg.get("hyst"):
            state = (v > on) if not state else (v > off)
        else:
            state = v > on
        lit[j] = state and (bk[j] == 1 if cfg.get("gate") else True)
    return lit

def runs(tt, mask):
    """continuous runs (gap <= 1.5 s) of True -> list of (start, end)"""
    out, cur = [], None
    for x, m in zip(tt, mask):
        if m and cur and x - cur[1] <= 1.5: cur[1] = x
        elif m: cur = [x, x]; out.append(cur)
        else: cur = None
    return out

MEMO = {}
def evaluate(cfg, S, Str, pct=30):
    rel = cfg.get("rel", False)
    fa, negmin, caught, natt = 0, 0.0, 0, 0
    for g in fights:
        # cutoff from training fights: smoothed in-sample scores on choke seconds
        mk = (id(Str[g]), rel)
        if mk not in MEMO:
            trpos = []
            for c in GRID:
                if fight[GRID[c][0]] == g: continue
                ii, tt, sm, bk = timeline(Str[g], c, rel)
                trpos.append(sm[kind[ii] == "pos"])
            MEMO[mk] = np.concatenate(trpos)
        trpos = MEMO[mk]
        on, off = np.percentile(trpos, pct), np.percentile(trpos, 10)
        for c in GRID:
            if fight[GRID[c][0]] != g: continue
            ii, tt, sm, bk = timeline(S, c, rel)
            lit = lit_series(sm, bk, on, off, cfg)
            isneg = kind[ii] == "neg"
            negmin += isneg.sum() / 60
            for a, b in runs(tt, lit & isneg):
                if cfg.get("min2") and b - a < 2: continue
                fa += 1
            keys = {F[i]["key"] for i in ii if kind[i] == "pos"}
            for key in keys:
                m = np.array([F[i]["key"] == key for i in ii])
                natt += 1
                caught += int(any(b - a >= 2 for a, b in runs(tt[m], lit[m])))
    return dict(fa_min=fa / negmin, caught=caught / natt, n_att=natt, neg_min=negmin)

def aucs(S):
    def a(m): mm = (y == 1) | m; return float(roc_auc_score(y[mm], S[mm]))
    return dict(auc=a(kind != "pos"), hard=a((kind == "pre") | ((kind == "neg") & (back == 1))))

variants = {
    "baseline": {},
    "1 2-s minimum": {"min2": 1},
    "2 back gate": {"gate": 1},
    "3 two cutoffs": {"hyst": 1},
    "4 per-fight cutoff": {"rel": 1},
    "5 short memory": {"mem": 1},
    "6 mirrored crops": {"flip": 1},
    "7 ViT-B-16": {"feat": "b16"},
    "8 hard cases x3": {"hard": 1},
    "all 8 combined": {"min2": 1, "gate": 1, "hyst": 1, "rel": 1, "mem": 1, "flip": 1, "feat": "b16", "hard": 1},
}
cache = {}
res = {}
for nm, cfg in variants.items():
    sk = (cfg.get("feat", "b32"), cfg.get("mem", 0), cfg.get("flip", 0), cfg.get("hard", 0))
    if sk not in cache: cache[sk] = lofo(cfg)
    S, Str = cache[sk]
    r = aucs(S); r.update(evaluate(cfg, S, Str))
    r["tradeoff"] = {p: evaluate(cfg, S, Str, pct=p) for p in (50, 10)}   # lights 50% / 90% of training choke seconds
    res[nm] = r
    print(nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "tradeoff"},
          {p: (round(v["fa_min"], 2), round(v["caught"], 2)) for p, v in r["tradeoff"].items()}, flush=True)
json.dump(res, open(SP / "retest_summary.json", "w"), indent=1)
