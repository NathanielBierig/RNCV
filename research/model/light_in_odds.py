"""Issue #22 step 2: does the choke-on light help the finish odds (model v0.8b)? Rules fixed before any result.

    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/model/light_in_odds.py --oof   light values (cached features only)
    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/model/light_in_odds.py         the comparison -> printed, for
                                                                                      reports/light_in_odds.md

Light value per attempt (no new model pass; cached CLIP B-16 features and saved timelines only):
  - the 41 frozen training fights: OUT-OF-FOLD light scores (leave-one-fight-out, the freeze recipe), so the light
    never saw the fight it scores;
  - fights left out of the freeze (the test fights + same-attacker fights): the frozen model on their cached crops
    (in practice only Rakhmonov v Prazeres; the test clips had no cached B-16 crops then and use the next line);
  - the new test fights: their frozen whole-clip timelines (frozen/<clip>.npz), never trained on.
  Value = the smoothed (trailing 3-s) continuous light score at the last 1-s grid second at or before start + 2 s,
  the finish model's 2-s mark. Not the on/off `lit` (its cutoffs were set on all out-of-fold scores). A grid second
  with no crop in its window has no value (attempt left out of the scored subset).

Finish model: v0.8b exactly as rerun_v07c_v08.build("v0.8") installs it (deep keep 0.50), plus ONE extra feature:
  light_z = (value - mean) / sd, mean and sd from the TRAINING attempts of each leave-one-fight-out fold. Attempts with
  no light value and all scenario cards get light_z = 0 (neutral: the training mean). Prior on its log-odds weight:
  mean 0 (no effect), sd 1.5 (RIDGE_SD, the same as the other hand-detail weights without a coach number).
  Every model trains on all usable attempts (the published v0.8b training set) and is scored on the SAME subset:
  usable attempts that have a light value.

Models compared (leave-one-fight-out):
  avg          always the training average (sm.leave_one_fight_out_base_rate)
  source       source-only baseline (finish-list vs other; rerun_v07c_v08.src_base)
  none         no detail: v0.8b machinery with every hand detail locked at x1.00 (prior mean 0, sd 1e-6), light locked
  light        light only: hand details locked, light free
  hand         v0.8b (hand labels), light locked
  hand+light   v0.8b plus the light
Score that decides: Brier at the 2-s mark on the scored subset; differences with a 95% range from resampling whole
fights 4,000 times (run_v03.boot_diff). Rule: the light may join the odds only if (hand+light) minus (hand) is <= 0
(it does not make them worse). Shown, never deciding: (light) minus (none), all models vs (source), Brier over every
second, log loss, AUC. This script changes no model file and no default; the owner decides.
PREREG A9: prints forecast scores only, no fitted odds multiplier for any hand detail.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf"), str(ROOT / "src"), str(ROOT / "tools")]
OOF = ROOT / "data/attempt_clf/choke_light/odds_light_values_2026-12-09.npz"
HAND = ["arm_under", "grip_f4", "grip_other", "legs_bt", "legs_hooks", "two_on_one", "chin_tucked", "flattened",
        "def_fatigue", "hand_tucked", "fatigue"]


def key(r):
    return r["fight_id"], r["round"], r["video_time_start"]


# ------------------------------------------------------------------------------------------------ light values
def make_oof():
    import json
    import choke_light_freeze as clf
    import light_versions as lv
    note = json.load(open(clf.FREEZE))
    tr = set(note["train_fights"]); ex = set(note["excluded_fights"])
    D = lv.frames(lambda f: f in tr, extra=False)
    print(f"frozen training set rebuilt: {len(set(D['fight']))} fights, {len(D['y'])} crops ({D['y'].sum()} choke)", flush=True)
    S = lv.oof(D, log=lambda s: print(s, flush=True))
    TL = lv.timelines(D, S)
    cut = lv.cutoffs(D, TL)
    print("reproduction of the freeze (out-of-fold): cutoff_on", round(cut["cutoff_on"], 4), "vs", round(note["cutoff_on"], 4),
          "| auc", round(cut["out_of_fold"]["auc"], 4), "vs", round(note["training_out_of_fold"]["auc"], 4),
          "| fp/min", round(cut["out_of_fold"]["fp_per_min"], 3), "caught", round(cut["out_of_fold"]["caught"], 3), flush=True)
    E = lv.frames(lambda f: f in ex, extra=False)
    m = np.load(clf.MODEL)
    SE = lv.score((m["mu"], m["sd"], m["w"], float(m["b"])), E["X"], E["Xf"])
    np.savez(OOF, clip=np.r_[D["clip"], E["clip"]], t=np.r_[D["t"], E["t"]], s=np.r_[S, SE],
             src=np.r_[np.full(len(S), "oof"), np.full(len(SE), "frozen_on_excluded")])
    print("saved", OOF.relative_to(ROOT).as_posix())


def light_values(rows):
    """key(row) -> (value, source) for usable attempts that have one."""
    import choke_light_freeze as clf
    z = np.load(OOF, allow_pickle=True)
    TL = {}
    for c in sorted(set(z["clip"])):
        m = z["clip"] == c
        g, sm_, filled = clf.timeline(z["t"][m], z["s"][m], z["t"][m].min(), z["t"][m].max())
        TL[c] = (g, np.where(filled, np.nan, sm_), str(z["src"][m][0]))
    for p in clf.OUT.glob("*.npz"):
        c = p.name[:-4]
        if c in TL:
            continue
        d = np.load(p)
        TL[c] = (d["t"], np.where(d["filled"], np.nan, d["score"]), "frozen_on_test_clip")
    out = {}
    for r in rows:
        c = r["video_url"]
        if c not in TL:
            continue
        g, s, src = TL[c]
        t2 = float(r["video_time_start"]) + 2.0
        j = np.searchsorted(g, t2, side="right") - 1
        if 0 <= j < len(g) and t2 - g[j] < 1.0 and np.isfinite(s[j]):
            out[key(r)] = (float(s[j]), src)
    return out


# ------------------------------------------------------------------------------------------------ finish model
def main():
    import model_v07 as m
    import refit_v08_all as R
    import rerun_v07c_v08 as rr
    import run_v07_coach as rc
    import state_model as sm
    from run_v03 import boot_diff

    rows = R.usable(R.read(ROOT / "phase3_labels/labels.csv"))
    LV = light_values(rows)
    scored = [r for r in rows if key(r) in LV]
    print(f"usable attempts {len(rows)} ({len({r['fight_id'] for r in rows})} fights); with a light value {len(scored)} "
          f"({len({r['fight_id'] for r in scored})} fights, {sum(r['outcome'] in sm.SUCCESS for r in scored)} finishes); "
          f"sources {dict(zip(*np.unique([LV[key(r)][1] for r in scored], return_counts=True)))}")
    m.D0.clear(); m.D0.update(m.round_d0(rows))

    orig_segments = m.segments
    LZ = {}

    def segments_light(r, dfat=None):
        z = LZ.get(key(r), 0.0)
        return [(a, b, np.r_[x, z]) for a, b, x in orig_segments(r, dfat)]

    def install(hand_free, light_free):
        rr.build("v0.8")
        sm.DEEP_TWO_ON_ONE_KEEP = rc.DEEP_KEEP_V08B
        if "light" not in m.FEATS:
            m.FEATS.append("light")
        if len(rc.MU) < 2 + len(m.FEATS):
            rc.MU = np.r_[rc.MU, 0.0]
        rc.MU[2 + m.FEATS.index("light")] = 0.0
        m.RIDGE_BY["light"] = m.RIDGE_SD if light_free else rc.LOCK_SD
        if not hand_free:
            for f in HAND:
                m.RIDGE_BY[f] = rc.LOCK_SD
                rc.COACH.pop(f, None)
                rc.MU[2 + m.FEATS.index(f)] = 0.0
        m.segments = segments_light

    def lofo(hand_free, light_free):
        install(hand_free, light_free)
        out = []
        for fid in sorted({r["fight_id"] for r in rows}):
            tr = [r for r in rows if r["fight_id"] != fid]
            v = np.array([LV[key(r)][0] for r in tr if key(r) in LV])
            mu, sd = v.mean(), v.std() + 1e-9
            LZ.clear(); LZ.update({k: (val - mu) / sd for k, (val, _) in LV.items()})
            beta = m.fit(tr, rr.CARDS)
            for r in rows:
                if r["fight_id"] == fid and key(r) in LV:
                    dur = sm.duration(r)
                    segs = [((bb - a) / dur, sm.predict(beta, x)) for a, bb, x in m.segments(r)]
                    out.append((float(r["outcome"] in sm.SUCCESS), sm.predict(beta, m.x_at(r, min(sm.LANDMARK, dur))), segs, r))
        return out

    keys = {key(r) for r in scored}
    res = {"avg (always the average)": [t for t in sm.leave_one_fight_out_base_rate(rows) if key(t[3]) in keys],
           "source-only baseline": [t for t in rr.src_base(rows) if key(t[3]) in keys],
           "none (no detail)": lofo(False, False),
           "light only": lofo(False, True),
           "hand (v0.8b)": lofo(True, False),
           "hand + light": lofo(True, True)}
    print(f"\n{'model':28s} {'n':>4s} {'Brier@2s':>9s} {'every-s':>8s} {'logloss':>8s} {'AUC':>5s}")
    for k, v in res.items():
        bl, bt, ll = sm.forecast_scores(v)
        print(f"{k:28s} {len(v):4d} {bl:9.3f} {bt:8.3f} {ll:8.3f} {rr.auc(v):5.2f}")
    print("\nDifferences at 2 s (a minus b; negative = a better), 95% range by fight:")
    for a, b in (("hand + light", "hand (v0.8b)"), ("light only", "none (no detail)"), ("light only", "hand (v0.8b)"),
                 ("hand (v0.8b)", "none (no detail)"), ("hand + light", "source-only baseline"),
                 ("hand (v0.8b)", "source-only baseline"), ("light only", "source-only baseline"),
                 ("none (no detail)", "avg (always the average)")):
        d, ci = boot_diff(res[a], res[b])
        d2, ci2 = rr.allsec_diff(res[a], res[b])
        print(f"  {a:14s} - {b:26s} @2s {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]   every-s {d2:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}]")
    d, ci = boot_diff(res["hand + light"], res["hand (v0.8b)"])
    print(f"\nRULE: light joins the odds only if (hand + light) - (hand) <= 0 at 2 s: {d:+.4f} -> "
          f"{'JOINS (not worse)' if d <= 0 else 'does NOT join (worse)'}")
    # light weight's sign/size on all data (the light is not a hand detail, so PREREG A9 does not cover it)
    install(True, True)
    v = np.array([LV[key(r)][0] for r in rows if key(r) in LV])
    LZ.clear(); LZ.update({k: (val - v.mean()) / v.std() for k, (val, _) in LV.items()})
    beta = m.fit(rows, rr.CARDS)
    print(f"light weight (hand + light, all data): x{np.exp(beta[2 + m.FEATS.index('light')]):.2f} odds per 1 sd of light score")
    install(False, True)
    beta = m.fit(rows, rr.CARDS)
    print(f"light weight (light only, all data):   x{np.exp(beta[2 + m.FEATS.index('light')]):.2f} odds per 1 sd of light score")
    fin = np.array([r["outcome"] in sm.SUCCESS for r in scored])
    val = np.array([LV[key(r)][0] for r in scored])
    print(f"light value at 2 s: finishes mean {val[fin].mean():.2f} (n={fin.sum()}), non-finishes {val[~fin].mean():.2f} (n={(~fin).sum()})")
    m.segments = orig_segments


if __name__ == "__main__":
    make_oof() if "--oof" in sys.argv else main()
