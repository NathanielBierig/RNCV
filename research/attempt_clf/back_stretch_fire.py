"""How often the attempt detector and the CLIP "choke on" light fire during labeled back-control stretches
(phase3_labels/back_control.csv): plain back control (back_only) vs the labeled choke seconds inside back_plus_choke
stretches. MEASUREMENT ONLY: nothing is tuned here; every setting below was fixed before the first run.
Report: reports/back_control_stretches.md.

    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/back_stretch_fire.py extract   # video -> features
    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/back_stretch_fire.py score     # features -> counts

Fixed settings (2026-12-08, before running):
- Video read only around the stretches: each stretch from 6 s before its start to 1 s after its end (so the detector's
  past 2-4 s context and the light's trailing 3 s are complete at the stretch start). Only seconds inside a stretch count.
- The 0.6-s stretch 1058.2-1058.8 (Chandler 2, round 3) lies inside 1057.7-1102.3 and looks accidental: skipped in the
  counts (not deleted from the CSV; the row was later removed in a cleanup). Rule: a stretch fully inside another stretch of the same clip is skipped.
- Regions: "choke" = seconds inside a labeled attempt window (labels.csv video_time_start..end) of that clip;
  "back, no choke" = stretch seconds outside every attempt window. Reported per stretch and pooled by kind.
- Detector = the app's live detector (tools/mvp/detector_live.py): detector v2 (CLIP ViT-B-32 on the pair crop, 2 frames/s,
  past 2/3/4 s context, logistic regression C=0.5 balanced), trained on ALL fights in data/attempt_clf/feats_crop.npz
  (none of these fights is in it: asserted), centred 5-frame (~2 s) smoothing, live gate on >= 0.40, off after 2 s < 0.25.
- Light = Part 3 best (ViT-B-16 neck crop + mirror, logistic regression C=0.1 balanced, score = mean of normal and mirror),
  trained on all 42 crop fights, on exactly the crops in its feature cache (crops saved later are ignored; none of
  these fights: asserted). Cutoffs by the out-of-fold rule of
  reports/choke_light_fusion.md row a: on = level lighting 70% of the out-of-fold choke seconds of all 42 fights, off = 90%.
  1-s grid, mean of the trailing 3 s, hysteresis.
- "Alarm" (both): an on-run of at least 2 s inside the region (gaps <= 1.5 s merged), as in the light harness.
  Also reported: % of region seconds on.
- Each stretch span gets its own context (no bleed across spans). CPU capped at 2 threads.
Added 2026-12-08 (second run, after the owner H-marked ~40 stretches; written before that run, nothing tuned):
- Clean-test videos (every clip named in phase3_labels/NEW_TEST_FIGHTS.md) are left out of extract and score: the clean
  test is run separately. (The first run counted 10 s of L126 back only; it is now left out too.)
- A clip's fight = its fight_id(s) in labels.csv by video_url (the fight_id/round columns of the new back_control.csv rows
  are unreliable: the H key kept the previous fight's id). Rounds are not used.
- Leave-one-fight-out: a stretch in a fight the models were trained on is scored by a detector and a light trained without
  that fight; the light's cutoffs then come from the out-of-fold choke seconds of the other fights only. Clips not in
  training keep the all-fight models (same as the first run).
- Assert: every counted stretch second lies inside a saved span.
Outputs (LOCAL ONLY, git-ignored, derived numbers, no pixels): data/back_stretch/<clip>.npz, data/back_stretch/summary.json.
"""
import collections, csv, json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "research/attempt_clf"), str(ROOT / "tools")]
OUT = ROOT / "data/back_stretch"
PRE, POST, NECK_FPS, DET_FPS, REF_THR, SIZE = 6.0, 1.0, 1.0, 2.0, 0.6, 224   # neck 1/s: the light uses a 1-s grid anyway (was 4/s; changed 2026-12-08 before any result, CPU was saturated)
TH_ON, TH_OFF, MIN_OFF = 0.40, 0.25, 2.0          # tools/mvp/detector_live.py
LIGHT_ON_PCT, LIGHT_OFF_PCT = 30, 10              # percentiles of choke seconds: 70% / 90% lit


def clean_test_clips():
    import re
    return set(re.findall(r"`([^`]+\.mp4)`", open(ROOT / "phase3_labels/NEW_TEST_FIGHTS.md", encoding="utf-8").read()))


def stretches():
    ct = clean_test_clips()
    rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/back_control.csv", encoding="utf-8")) if r["video_url"] not in ct]
    S = [dict(clip=r["video_url"], fight=r["fight_id"], rnd=r["round"], a=float(r["start_s"]), b=float(r["end_s"]),
              kind=r["kind"]) for r in rows]
    for s in S:
        s["skip"] = any(o is not s and o["clip"] == s["clip"] and o["a"] <= s["a"] and s["b"] <= o["b"]
                        and (o["b"] - o["a"]) > (s["b"] - s["a"]) for o in S)
    return S


def spans(S):
    by = collections.defaultdict(list)
    for s in S:
        if not s["skip"]:
            by[s["clip"]].append((max(0.0, s["a"] - PRE), s["b"] + POST))
    out = {}
    for c, sp in by.items():
        m = []
        for lo, hi in sorted(sp):
            if m and lo <= m[-1][1]: m[-1] = (m[-1][0], max(m[-1][1], hi))
            else: m.append((lo, hi))
        out[c] = m
    return out


# ---------------- extract ----------------
def extract():
    import cv2, onnxruntime as ort, open_clip, torch
    from PIL import Image, ImageOps
    torch.set_num_threads(2)
    _O = ort.InferenceSession
    def capped(p, sess_options=None, providers=None, **kw):
        so = sess_options or ort.SessionOptions(); so.intra_op_num_threads, so.inter_op_num_threads = 2, 1
        return _O(p, sess_options=so, providers=providers, **kw)
    ort.InferenceSession = capped
    import attempt_clf as ac
    from referee import referee_score
    from save_neck_crops import neck_square
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    m32, _, p32 = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); m32.eval()
    m16, _, p16 = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k"); m16.eval()

    class Once:
        """Runs the pose model once per frame; attempt_clf.pair_crop reuses the result (same boxes, no referee filter)."""
        def __init__(self): self.key = None
        def __call__(self, frame, **kw):
            if self.key is not frame:
                self.res = det(frame, nms_thr=0.65, score_thr=0.25); self.last_boxes = det.last_boxes; self.key = frame
            return self.res
    once = Once()

    def enc(model, ims):
        with torch.no_grad():
            e = model.encode_image(torch.stack(ims)).float()
        return (e / e.norm(dim=-1, keepdim=True)).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[2:])                          # optional: clip names to extract (timing trial)
    for clip, sp in spans(stretches()).items():
        if only and clip not in only: continue
        out = OUT / f"{clip}.npz"
        if out.exists():
            print(clip, "done already", flush=True); continue
        cap = cv2.VideoCapture(str(ac.clip_path(clip)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / DET_FPS)))          # same frame step rule as attempt_clf._extract_new
        D = dict(dX=[], dt=[], dspan=[], nX=[], nXm=[], nt=[], nspan=[])
        for si, (lo, hi) in enumerate(sp):
            cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
            i, nxt = 0, lo
            while True:
                ok = cap.grab(); t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not ok or t > hi: break
                want_d, want_n = (i % step == 0 and t >= lo), t >= nxt
                i += 1
                if not (want_d or want_n): continue
                _, f = cap.retrieve()
                if want_d:
                    g = ac.pair_crop(once, f)
                    D["dX"].append(enc(m32, [p32(Image.fromarray(cv2.cvtColor(g, cv2.COLOR_BGR2RGB)))])[0])
                    D["dt"].append(t); D["dspan"].append(si)
                if want_n:
                    nxt = t + 1 / NECK_FPS
                    k, s = once(f); b = once.last_boxes
                    fighters = [j for j in range(len(b)) if referee_score(f, k[j], s[j]) <= REF_THR]
                    if not fighters: continue
                    top = b[fighters[0]]
                    keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
                    sq = neck_square(k, s, b, keep)
                    if sq is None: continue
                    cx, cy, half = sq; H, W = f.shape[:2]
                    x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
                    if x1 - x0 < 20 or y1 - y0 < 20: continue
                    # same pixels as a saved crop: resized to 224 and JPEG-encoded at quality 90, then read back
                    jpg = cv2.imdecode(cv2.imencode(".jpg", cv2.resize(f[y0:y1, x0:x1], (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)
                    im = Image.fromarray(cv2.cvtColor(jpg, cv2.COLOR_BGR2RGB))
                    e = enc(m16, [p16(im), p16(ImageOps.mirror(im))])
                    D["nX"].append(e[0]); D["nXm"].append(e[1]); D["nt"].append(t); D["nspan"].append(si)
            print(f"{clip} span {si} {lo:.1f}-{hi:.1f}: det {len(D['dt'])}, neck {len(D['nt'])}", flush=True)
        cap.release()
        tmp = OUT / f"{clip}.tmp.npz"
        np.savez_compressed(tmp, **{k: np.array(v) for k, v in D.items()}, fps=fps)
        tmp.replace(out)


# ---------------- score ----------------
def runs(tt, mask):                                   # copied from choke_light_fusion.py
    out, cur = [], None
    for x, m in zip(tt, mask):
        if m and cur and x - cur[1] <= 1.5: cur[1] = x
        elif m: cur = [x, x]; out.append(cur)
        else: cur = None
    return out


def hyst(sm, on, off):                                # copied from choke_light_fusion.py
    lit = np.zeros(len(sm), bool); state = False
    for j, v in enumerate(sm):
        state = (v > on) if not state else (v > off); lit[j] = state
    return lit


def trailing3(tt, ss):                                # choke_light_fusion.smooth on given arrays
    lo = np.searchsorted(tt, tt - 3, side="right"); hi = np.arange(1, len(tt) + 1)
    cs = np.concatenate([[0], np.cumsum(ss)])
    return (cs[hi] - cs[lo]) / (hi - lo)


def grid_1s(tt):
    keep, last = [], -1e9
    for i, x in enumerate(tt):
        if x - last >= 0.9: keep.append(i); last = x
    return np.array(keep, int)


def gate(t, p):                                       # detector_live.Gate over the whole score series
    on, below, out = False, None, np.zeros(len(t), bool)
    for j, (now, v) in enumerate(zip(t, p)):
        if not on and v >= TH_ON: on, below = True, None
        elif on:
            if v < TH_OFF:
                below = now if below is None else below
                if now - below >= MIN_OFF: on = False
            else: below = None
        out[j] = on
    return out


def light_model(new_fights):
    """Returns get(fights_to_leave_out) -> (score_fn, on, off). Empty set = all 42 fights (first-run behaviour)."""
    """Part 3 best light trained on all 42 crop fights; cutoffs from their out-of-fold choke seconds (fusion row a)."""
    from sklearn.linear_model import LogisticRegression
    SP = ROOT / "data/attempt_clf/choke_light"
    z = np.load(SP / "feats_light.npz", allow_pickle=True)
    order = {p: k for k, p in enumerate(z["p"])}
    rows = [r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["sub_type"] == "rnc"]
    allrows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    by = collections.defaultdict(list)
    for r in rows: by[r["video_url"]].append(r)
    spans_all = collections.defaultdict(list)
    for r in allrows: spans_all[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))
    F = []                                            # frame list as in choke_light_fusion.py, new fights left out
    for clip, rs in sorted(by.items()):
        if rs[0]["fight_id"] in new_fights: continue
        d = ROOT / "data/crops" / clip
        if not (d / "index.csv").exists(): continue
        sp =[(float(r["video_time_start"]), float(r["video_time_end"])) for r in rs]
        for i in csv.DictReader(open(d / "index.csv")):
            if str(d / i["file"]) not in order: continue   # only crops the light was built on (later crops: new fights, re-saves)
            tt = float(i["t"])
            ins = [k for k, (a, b) in enumerate(sp) if a <= tt <= b]
            if ins: kind = "pos"
            elif any(a - 2 <= tt < a for a, b in sp) and not any(a <= tt <= b for a, b in spans_all[clip]): kind = "pre"
            else: continue
            F.append(dict(clip=clip, t=tt, path=str(d / i["file"]), kind=kind, fight=rs[0]["fight_id"]))
        dn = ROOT / "data/crops_neg" / clip
        if (dn / "index.csv").exists():
            for i in csv.DictReader(open(dn / "index.csv")):
                if str(dn / i["file"]) not in order: continue
                F.append(dict(clip=clip, t=float(i["t"]), path=str(dn / i["file"]), kind="neg", fight=rs[0]["fight_id"]))
    ix = np.array([order[f["path"]] for f in F])
    X, Xf = np.load(SP / "feats_b16.npy")[ix], np.load(SP / "feats_b16_flip.npy")[ix]
    y = np.array([f["kind"] == "pos" for f in F]).astype(int)
    kind = np.array([f["kind"] for f in F]); fight = np.array([f["fight"] for f in F])
    clip = np.array([f["clip"] for f in F]); t = np.array([f["t"] for f in F])
    fights = sorted(set(fight))
    assert len(fights) == 42 and not (set(fights) & new_fights), len(fights)
    cfight = {c: fight[clip == c][0] for c in set(clip)}

    def fit(tr):
        Xtr = np.vstack([X[tr], Xf[tr]]); ytr = np.concatenate([y[tr], y[tr]])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((Xtr - mu) / sd, ytr)
        return lambda A, B: (clf.decision_function((A - mu) / sd) + clf.decision_function((B - mu) / sd)) / 2
    S = np.zeros(len(F))
    for g in fights:                                  # out-of-fold scores (as choke_light_fusion.lofo)
        te = fight == g; S[te] = fit(~te)(X[te], Xf[te])
    tp = {}
    for c in sorted(set(clip)):                       # 1-s grid per clip over all its frames, trailing 3 s, choke seconds
        ii = np.where(clip == c)[0]; ii = ii[np.argsort(t[ii])]; ii = ii[grid_1s(t[ii])]
        tp[c] = trailing3(t[ii], S[ii])[kind[ii] == "pos"]
    cache = {}
    def get(leave_out):
        key = frozenset(leave_out) & set(fights)
        if key not in cache:
            tpk = np.concatenate([v for c, v in tp.items() if cfight[c] not in key])
            cache[key] = (fit(~np.isin(fight, list(key))), float(np.percentile(tpk, LIGHT_ON_PCT)),
                          float(np.percentile(tpk, LIGHT_OFF_PCT)), 42 - len(key))
        return cache[key]
    return get, len(F)


def score():
    from sklearn.linear_model import LogisticRegression
    sys.argv.append("--crop")
    import detector_v2 as d2
    S = stretches()
    labs = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    cfights = collections.defaultdict(set)            # clip -> fight(s), from labels.csv only
    for r in labs: cfights[r["video_url"]].add(r["fight_id"])
    ct = clean_test_clips()
    ct_fights = {r["fight_id"] for r in labs if r["video_url"] in ct}
    DX, Dy, Dfight, Dclip, _ = d2.load_features("_crop")
    DC = d2.add_context(DX, Dclip)
    assert not (set(Dfight) & ct_fights), set(Dfight) & ct_fights
    dcache = {}
    def det_for(lo):
        key = frozenset(lo) & set(Dfight)
        if key not in dcache:
            tr = ~np.isin(Dfight, list(key))
            dcache[key] = (LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(DC[tr], Dy[tr]),
                           len(set(Dfight[tr])))
        return dcache[key]
    light_get, nfr = light_model(ct_fights)
    print(f"detector features: {len(set(Dfight))} fights; light: 42 fights ({nfr} crops)", flush=True)
    att = collections.defaultdict(list)
    for r in labs: att[r["video_url"]].append((float(r["video_time_start"]), float(r["video_time_end"])))

    per, pooled = [], collections.defaultdict(lambda: collections.defaultdict(float))
    models = {}
    for clip in sorted({s["clip"] for s in S}):
        z = np.load(OUT / f"{clip}.npz")
        for s in S:                                   # every counted second inside a saved span
            if s["clip"] == clip and not s["skip"]:
                d = np.sort(np.concatenate([[s["a"] - PRE], z["dt"][(z["dt"] >= s["a"] - PRE) & (z["dt"] <= s["b"])], [s["b"]]]))
                assert np.diff(d).max() <= 1.0, (clip, s["a"], s["b"], np.diff(d).max())   # no hole > 1 s in the saved detector frames
        det, ndf = det_for(cfights[clip])
        light, L_ON, L_OFF, nlf = light_get(cfights[clip])
        models[clip] = dict(det_fights=ndf, light_fights=nlf, light_on=L_ON, light_off=L_OFF)
        print(clip, models[clip], flush=True)
        dt, dl = np.zeros(0), np.zeros(0, bool)
        dts, dls = [], []
        for si in sorted(set(z["dspan"].tolist())):  # detector: own context per span, centred 5-frame smoothing, live gate
            m = z["dspan"] == si
            p = det.predict_proba(d2.add_context(z["dX"][m], np.zeros(m.sum(), int)))[:, 1]
            p = np.convolve(p, np.ones(5) / 5, mode="same")
            dts.append(z["dt"][m]); dls.append(gate(z["dt"][m], p))
        dt, dl = np.concatenate(dts), np.concatenate(dls)
        lts, lls = [], []
        for si in sorted(set(z["nspan"].tolist())):  # light: 1-s grid, trailing 3 s, hysteresis
            m = np.where(z["nspan"] == si)[0]
            sc = light(z["nX"][m], z["nXm"][m]); tt = z["nt"][m]
            gi = grid_1s(tt); tt, sc = tt[gi], sc[gi]
            lts.append(tt); lls.append(hyst(trailing3(tt, sc), L_ON, L_OFF))
        lt, ll = np.concatenate(lts), np.concatenate(lls)
        for s in [s for s in S if s["clip"] == clip and not s["skip"]]:
            for region in ("back_no_choke", "choke"):
                rec = dict(clip=clip, rnd=s["rnd"], a=s["a"], b=s["b"], kind=s["kind"], region=region)
                for name, tt, lit in (("det", dt, dl), ("light", lt, ll)):
                    inside = (tt >= s["a"]) & (tt <= s["b"])
                    inatt = np.array([any(a <= x <= b for a, b in att[clip]) for x in tt], bool)
                    rm = inside & (inatt if region == "choke" else ~inatt)
                    if not rm.any(): continue
                    secs = rm.sum() / (DET_FPS if name == "det" else 1.0)
                    al = sum(1 for a, b in runs(tt, lit & rm) if b - a >= 2)
                    rec[name] = dict(seconds=float(secs), pct_on=float(lit[rm].mean()), alarms=al)
                    key = ("back_only" if s["kind"] == "back_only" else "back+choke: " + region)
                    P = pooled[(key, name)]
                    P["seconds"] += secs; P["on_seconds"] += lit[rm].mean() * secs; P["alarms"] += al; P["stretches"] += 1
                if "det" in rec or "light" in rec: per.append(rec)
    summary = dict(models=models, per_stretch=per,
                   pooled={f"{k[0]} | {k[1]}": dict(v, pct_on=v["on_seconds"] / v["seconds"], alarms_per_min=60 * v["alarms"] / v["seconds"])
                           for k, v in pooled.items()},
                   skipped=[dict(clip=s["clip"], a=s["a"], b=s["b"]) for s in S if s["skip"]])
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    for r in per:
        print(r)
    for k, v in summary["pooled"].items():
        print(f"{k:40s} {v['seconds']:7.1f} s  on {100 * v['pct_on']:5.1f}%  alarms {int(v['alarms'])}  ({v['alarms_per_min']:.2f}/min)")


if __name__ == "__main__":
    {"extract": extract, "score": score}[sys.argv[1]]()
