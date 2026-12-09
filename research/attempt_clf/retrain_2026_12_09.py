"""Dated retrain 2026-12-09: the arm reader, the flattened reader and the choke-on light, now INCLUDING the new-fight
test attempts (phase3_labels/NEW_TEST_FIGHTS.md). The one-time test (#22 step 1, reports/newfight_test.md) has run,
so those attempts may join training. Recipes unchanged; only the training fights change.

    %USERPROFILE%\\.venvs\\ufc-cv\\Scripts\\python -I research/attempt_clf/retrain_2026_12_09.py --neg-crops
        no-choke crops (1 frame/s, save_nochoke_crops.py steps) for the test clips with attempts only (ufc-cv venv:
        the back-control flag needs pandas, which the clip venv lacks)
    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/retrain_2026_12_09.py --prep-light
        CLIP B-16 features (normal + mirrored) for their attempt crops and those no-choke crops -> a DATED extra feature file
        (data/attempt_clf/choke_light/feats_b16_extra_2026-12-09.npz). The CLIP chat's feats_b16*.npy are not touched.
    ... --readers   cross-validated scores, frozen fights vs frozen fights + test fights; writes the dated fight lists
                    and models (never the frozen lists)
    ... --light     out-of-fold scores: frozen fights, + the same-attacker fights left out of the freeze, + the test fights; writes the
                    dated light note and model (never choke_light_freeze.json or frozen_model.npz)

Never run arm_reader.py, clip_details_try.py --freeze or choke_light_freeze.py fit for this: they overwrite the
frozen files. These new versions have NO clean test left (only cross-validation); the frozen versions keep the
clean new-fight score. UFC pixels stay local (data/ is git-ignored).
"""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf"), str(ROOT / "src"), str(ROOT / "tools")]
TAG = "2026-12-09"
HERE = ROOT / "research/attempt_clf"
DATA = ROOT / "data/attempt_clf"
NOTE = HERE / f"retrain_{TAG}.json"


def test_clips():
    import newfight_test as nt
    return {c for c, _ in nt.table()}


def note_update(part, d):
    n = json.loads(NOTE.read_text(encoding="utf-8")) if NOTE.exists() else {"date": TAG}
    n[part] = d
    NOTE.write_text(json.dumps(n, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ light inputs
def neg_crops():
    """Step 1 (ufc-cv venv: needs pandas for the back-control flag; the clip venv has none)."""
    import attempt_clf as ac
    import save_nochoke_crops as snc
    rows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    tests = {c for c in test_clips() if any(r["video_url"] == c and r["sub_type"] == "rnc" for r in rows)}
    real = ac.clip_path
    ac.clip_path = lambda name: real(name) if name in tests else ROOT / "data/clips/_not_a_test_clip_"
    snc.main()                                                # skips clips whose crops_neg already exist
    ac.clip_path = real


def prep_light():
    """Step 2 (clip venv): B-16 features for the test clips' attempt crops and no-choke crops."""
    import choke_light_freeze as clf
    import light_versions as lv
    import cv2
    rows = clf.label_rows()
    tests = {c for c in test_clips() if any(r["video_url"] == c and r["sub_type"] == "rnc" for r in rows)}
    assert all((ROOT / "data/crops_neg" / c / "index.csv").exists() for c in tests), "run --neg-crops (ufc-cv venv) first"
    order, _, _ = lv.feature_table(extra=False)
    todo = []
    for c in sorted(tests):
        for base in ("data/crops", "data/crops_neg"):
            d = ROOT / base / c
            if (d / "index.csv").exists():
                todo += [str(d / i["file"]) for i in csv.DictReader(open(d / "index.csv")) if str(d / i["file"]) not in order]
    print(f"B-16 features to compute: {len(todo)} crops from {sorted(tests)}", flush=True)
    L = clf.Light()
    X, Xf = [], []
    for k in range(0, len(todo), 64):
        a, b = L.feats([cv2.imread(p) for p in todo[k:k + 64]])
        X.append(a); Xf.append(b)
        print(f"  {min(k + 64, len(todo))}/{len(todo)}", flush=True)
    np.savez(lv.EXTRA, p=np.array(todo), X=np.concatenate(X), Xf=np.concatenate(Xf))
    print("saved", lv.EXTRA.relative_to(ROOT).as_posix())


# ------------------------------------------------------------------------------------------------ readers
def readers():
    import arm_reader as ar
    import clip_details_try as cdt
    tests = test_clips()
    out = {}
    for name, frozen_list, loader in (("arm", ar.FROZEN, lambda: ar.load_neck_crops()),
                                      ("flattened", cdt.FROZEN, lambda: (lambda t: (t[0], t[1], t[2], t[3], t[4], t[6], t[7]))(cdt.load("flattened")))):
        rows, X, Xm, key, el, y, truth = loader()
        old = {x for x in frozen_list.read_text(encoding="utf-8").split("\n") if x}
        tf = {rows[k]["fight_id"] for k in key if rows[k]["video_url"] in tests}
        res = {}
        for label, fs in (("frozen fights (today's labels)", old), ("frozen + test fights", old | tf)):
            sel = np.array([rows[k]["fight_id"] in fs for k in key])
            tr = {k: v for k, v in truth.items() if rows[k]["fight_id"] in fs}
            f, t, s = ar.cross_validate(rows, X[sel], Xm[sel], key[sel], el[sel], y[sel], tr, ar.attacker_groups(rows, key[sel]))
            sm_ = ar.score_summary(f, t, s)
            res[label] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in sm_.items()}
            print(f"{name:9s} {label:32s} {sm_['n']:3d} attempts {sm_['fights']:2d} fights ({sm_['under']} positive): "
                  f"ROC-AUC {sm_['auc']:.2f} ({sm_['lo']:.2f}-{sm_['hi']:.2f}) kappa {sm_['kappa']:.2f} "
                  f"balanced {sm_['bal']:.0%}", flush=True)
        newf = sorted(old | tf)
        fights_file = HERE / f"{name}_fights_{TAG}.txt"
        fights_file.write_text("\n".join(newf), encoding="utf-8")
        sel = np.array([rows[k]["fight_id"] in (old | tf) for k in key]) & (y >= 0) & (el >= 0)
        mdl = ar.LogisticRegression(C=ar.C, max_iter=3000, class_weight="balanced").fit(np.vstack([X[sel], Xm[sel]]), np.r_[y[sel], y[sel]])
        mfile = DATA / f"{name}_reader_{TAG}.npz"
        np.savez(mfile, coef=mdl.coef_, intercept=mdl.intercept_, classes=mdl.classes_)
        unused = sorted({rows[k]["video_url"] for k in truth if truth[k] >= 0 and rows[k]["fight_id"] not in (old | tf)})
        out[name] = {"recipe": "unchanged from the frozen version (see its script docstring)", "frozen_list": frozen_list.name,
                     "new_list": fights_file.name, "model": mfile.relative_to(ROOT).as_posix(),
                     "test_fights_added": sorted(tf), "cv": res, "n_train_crops": int(sel.sum()),
                     "labeled_clips_still_unused": unused}
        print(f"  wrote {fights_file.name} ({len(newf)} fights) and {mfile.name}; labeled clips still unused: {unused}", flush=True)
    note_update("readers", out)


# ------------------------------------------------------------------------------------------------ light
def light():
    import choke_light_freeze as clf
    import light_versions as lv
    assert lv.EXTRA.exists(), "run --prep-light first"
    note = json.load(open(clf.FREEZE))
    rows = clf.label_rows()
    tests = test_clips()
    tf = {r["fight_id"] for r in rows if r["video_url"] in tests and r["sub_type"] == "rnc"}
    base, ex = set(note["train_fights"]), set(note["excluded_fights"])
    res = {}
    shared = ex - tf                    # the freeze's excluded list = the test fights + fights by the same attackers
    for label, fs in (("frozen fights", base), ("+ same-attacker fights left out of the freeze", base | shared),
                      ("+ test fights (new version)", base | ex | tf)):
        D = lv.frames(lambda f: f in fs, extra=True)
        S = lv.oof(D)
        cut = lv.cutoffs(D, lv.timelines(D, S))
        o = cut["out_of_fold"]
        res[label] = {"fights": len(set(D["fight"])), "crops": int(len(D["y"])), "choke_crops": int(D["y"].sum()), **cut}
        print(f"light {label:36s} {len(set(D['fight'])):2d} fights {len(D['y']):5d} crops: on = {cut['on_percentile']}th pct, "
              f"caught {o['caught']:.0%} of {int(o['attempts'])}, fp/min {o['fp_per_min']:.2f} over {o['nochoke_min']:.0f} min, "
              f"ROC-AUC {o['auc']:.3f} ({o['lo']:.3f}-{o['hi']:.3f})", flush=True)
    final = res["+ test fights (new version)"]
    fs = base | ex | tf
    D = lv.frames(lambda f: f in fs, extra=True)
    mu, sd, w, b0 = lv.train(D, np.ones(len(D["y"]), bool))
    mfile = clf.SP / f"model_{TAG}.npz"
    np.savez(mfile, mu=mu, sd=sd, w=w, b=b0)
    out = {"date": TAG, "made": str(date.today()),
           "recipe": "same as choke_light_freeze.json (2026-12-08); only the training fights change",
           "train_fights": sorted(fs), "added_vs_freeze": {"same_attacker_fights": sorted(shared), "test_fights": sorted(tf)},
           "cutoff_on": final["cutoff_on"], "cutoff_off": final["cutoff_off"], "on_percentile": final["on_percentile"],
           "fill_score": final["fill_score"], "model": mfile.relative_to(ROOT).as_posix(),
           "extra_features": lv.EXTRA.relative_to(ROOT).as_posix(),
           "steps": {k: {kk: vv for kk, vv in v.items() if kk != "sweep"} for k, v in res.items()},
           "caveat": "no clean test left: these are cross-validated (out-of-fold) numbers only. The frozen light keeps "
                     "the clean new-fight score (reports/newfight_test.md)."}
    (HERE / f"choke_light_{TAG}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    note_update("light", {"note": f"choke_light_{TAG}.json", **out["steps"]})
    print(f"wrote choke_light_{TAG}.json and {mfile.name}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--neg-crops" in a:
        neg_crops()
    if "--prep-light" in a:
        prep_light()
    if "--readers" in a:
        readers()
    if "--light" in a:
        light()
    if not a:
        sys.exit(__doc__)
