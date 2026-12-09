"""Refit model v0.8 on every usable labeled attempt and compare with v0.8 as published (73 attempts / 43 fights).

    python research/model/refit_v08_all.py [old_labels.csv]      (stdout -> reports/refit_v08_all.md is written by hand)

Same recipe as explore_v08.py / calibrate_v08.py (coach priors, hooks + chin shrunk to no effect, leave-one-fight-out).
Sections:
  0. Why attempts are dropped (current file and the 2026-11-01 snapshot)
  1. Harness check: the old snapshot must reproduce the published v0.8 numbers (Brier 0.245 / 0.244, slope 0.55)
  2. Refit on everything: LOFO Brier vs the average, calibration, multipliers
  3. Frozen v0.8 (fit on the old snapshot only) scored on the fights that are new = a real hold-out
  4. Labels-only (Firth, no priors) multipliers, old vs new
Nothing is written to labels.csv, PREREG or the model files.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

import model_v07 as m
import run_v07_coach as rc
import state_model as sm
from run_v03 import boot_diff

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/rnc_science"))
import prereg_analysis as pa  # noqa: E402


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def usable(rows, why=False):
    keep, dropped = [], []
    for r in rows:
        reasons = []
        if "excluded_" in r["notes"]:
            reasons.append("note says excluded_")
        if r["sub_type"] != "rnc":
            reasons.append(f"sub_type={r['sub_type']} (not a rear-naked choke)")
        if r["outcome"] == "bell":
            reasons.append("outcome=bell (round ended mid-choke: censored, no result)")
        (dropped if reasons else keep).append((r, reasons) if reasons else r)
    return (keep, dropped) if why else keep


def setup():
    rc.setup()
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    sm.USE_FATIGUE = False
    return list(csv.DictReader(open(m.HERE / "priors_v07.csv", encoding="utf-8")))


def calib_fit(preds):
    """Logistic recalibration of the LOFO 2-s predictions: logit(obs) = a + b*logit(pred)."""
    y = np.array([a for a, _, _, _ in preds])
    z = np.array([math.log(p / (1 - p)) for _, p, _, _ in preds])
    X = np.c_[np.ones_like(z), z]
    be = np.zeros(2)
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ be))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        be += np.linalg.solve(H, X.T @ (y - p))
    return be


def mult_table(rows, cards):
    beta, cov = rc.fit_cov(rows, cards)
    out = {}
    for i, f in enumerate(m.FEATS):
        se = math.sqrt(cov[2 + i, 2 + i])
        out[f] = (math.exp(beta[2 + i]), math.exp(beta[2 + i] - 1.2816 * se), math.exp(beta[2 + i] + 1.2816 * se))
    return out


FEAT = ["arm_under", "grip_f4", "grip_other", "legs_bt", "legs_hooks", "two_on_one", "hand_tucked", "flattened"]


def labels_only(rows):
    def row(r):
        st = sm.state_at(r, sm.LANDMARK)
        arm = {"under_chin": 1.0, "over_jaw": 0.0}.get(st.get("choke_arm_position", ""))
        g, c = st.get("rnc_style", ""), st.get("control", "")
        f4, ot = (1.0, 0.0) if g == "figure_four" else (0.0, 1.0) if g in ("palm_to_palm", "gable", "wrist_pull") else (0.0, 0.0) if g in ("one_arm", "short_choke") else (None, None)
        bt, ho = (1.0, 0.0) if c == "body_triangle" else (0.0, 1.0) if c == "two_hooks" else (0.0, 0.0) if c in ("one_hook", "none") else (None, None)
        b = lambda k: {"True": 1.0, "False": 0.0}.get(st.get(k, ""))
        x = [1.0, arm, f4, ot, bt, ho, b("defender_two_on_one"), b("choking_hand_tucked"), b("opponent_flattened")]
        return None if None in x else x
    pairs = [(row(r), r["outcome"] in sm.SUCCESS) for r in rows if row(r)]
    X = np.array([x for x, _ in pairs]); y = np.array([v for _, v in pairs], float)
    beta, pl = pa.firth(X, y)
    out = {}
    for j, f in enumerate(FEAT, start=1):
        lo, hi = pa.profile_ci(X, y, j, beta, pl)
        out[f] = (math.exp(beta[j]), math.exp(lo), math.exp(hi))
    return len(y), int(y.sum()), out


def main():
    cards = setup()
    old_path = sys.argv[1] if len(sys.argv) > 1 else None
    all_rows_raw = read(ROOT / "phase3_labels/labels.csv")
    new_rows, dropped = usable(all_rows_raw, why=True)
    print("== 0. Dropped rows, current labels.csv ==")
    print(f"rows in file {len(all_rows_raw)} ({len({r['fight_id'] for r in all_rows_raw})} fights); usable {len(new_rows)} "
          f"({len({r['fight_id'] for r in new_rows})} fights)")
    for r, why in dropped:
        print(f"  dropped: {r['attacker']} v {r['defender']} R{r['round']} {r['outcome']} -> {'; '.join(why)}")
    print("found_via of usable:", {k: sum(r['found_via'] == k for r in new_rows) for k in {r['found_via'] for r in new_rows}})
    print("finishes", sum(r["outcome"] in sm.SUCCESS for r in new_rows), "of", len(new_rows))
    unk = {k: sum(r[k] in ("", "unclear") for r in new_rows) for k in
           ("choke_arm_position", "control", "rnc_style_at_L", "defender_two_on_one", "chin_tucked", "choking_hand_tucked", "opponent_flattened")}
    print("unknown/unclear fields among usable:", unk)

    if old_path:
        old_raw = read(old_path)
        old_rows, old_dropped = usable(old_raw, why=True)
        print(f"\nold snapshot: rows {len(old_raw)} usable {len(old_rows)} fights {len({r['fight_id'] for r in old_rows})}; dropped:",
              [f"{r['attacker']} v {r['defender']} ({'; '.join(w)})" for r, w in old_dropped])
        print("old finishes", sum(r["outcome"] in sm.SUCCESS for r in old_rows), "of", len(old_rows))

    def evaluate(rows, label):
        m.D0.clear(); m.D0.update(m.round_d0(rows))
        res = {"always the average": sm.leave_one_fight_out_base_rate(rows), "v0.8": m.lofo(rows, cards)}
        print(f"\n-- {label}: {len(rows)} attempts, {len({r['fight_id'] for r in rows})} fights, finishes {sum(r['outcome'] in sm.SUCCESS for r in rows)} --")
        print(f"{'model':22s} {'Brier@2s':>9s} {'all-sec':>8s} {'logloss':>8s}")
        for k, v in res.items():
            bl, bt, ll = sm.forecast_scores(v)
            print(f"{k:22s} {bl:9.3f} {bt:8.3f} {ll:8.3f}")
        d, ci = boot_diff(res["v0.8"], res["always the average"])
        print(f"v0.8 minus average @2s: {d:+.3f} 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        # all-second skill: time-weighted squared error difference by fight bootstrap
        ka = {}
        for tag, v in res.items():
            for yy, _, s, r in v:
                ka.setdefault(tag, {})[(r["fight_id"], r["round"], r["video_time_start"])] = sum(w * (p - yy) ** 2 for w, p in s)
        keys = list(ka["v0.8"]); fights = sorted({k[0] for k in keys})
        dd = {f: [ka["v0.8"][k] - ka["always the average"][k] for k in keys if k[0] == f] for f in fights}
        rng = np.random.default_rng(0)
        bs = [np.mean(sum((dd[f] for f in rng.choice(fights, len(fights))), [])) for _ in range(4000)]
        print(f"v0.8 minus average over every second: {np.mean(sum(dd.values(), [])):+.3f} 95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
        a, b = calib_fit(res["v0.8"])
        print(f"calibration slope b={b:.2f}, intercept a={a:+.2f}")
        for lo, hi, n, mp, ob in sm.calibration_table(res["v0.8"], edges=(0, .3, .5, .7, 1.0001)):
            print(f"  bin {lo:.1f}-{min(hi,1):.1f}: n={n:3d} predicted {mp:.2f} observed {ob:.2f}")
        # variant check: do the other explore_v08 variants change the answer?
        return res

    print("\n== 1. Harness check: old snapshot ==")
    old_res = None
    if old_path:
        old_res = evaluate(old_rows, "old snapshot (should match published v0.8: 0.244/0.256 @2s, 0.223 all-sec, slope 0.55)")
        print("fitted multipliers (priors + labels), old:")
        mt_old = mult_table(old_rows, cards)
        for f, (v, lo, hi) in mt_old.items():
            print(f"  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})")
        n0, f0, lo_old = labels_only(old_rows)
        print(f"labels only, old: {n0} attempts with all details known, {f0} finishes")
        for f, (v, lo, hi) in lo_old.items():
            print(f"  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})")

    print("\n== 2. Refit on every usable attempt ==")
    new_res = evaluate(new_rows, "all usable")
    print("fitted multipliers (priors + labels), all:")
    mt_new = mult_table(new_rows, cards)
    for f, (v, lo, hi) in mt_new.items():
        print(f"  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})  coach prior x{rc.COACH.get(f, 1.0):.2f}")
    n1, f1, lo_new = labels_only(new_rows)
    print(f"labels only, all: {n1} attempts with all details known, {f1} finishes")
    for f, (v, lo, hi) in lo_new.items():
        print(f"  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})")
    # labels-only on the 17 new fights alone: do the new data agree with the old?
    if old_path:
        old_f = {r["fight_id"] for r in old_rows}
        only_new = [r for r in new_rows if r["fight_id"] not in old_f]
        print(f"\nattempts in fights that are NOT in the old snapshot: {len(only_new)} from {len({r['fight_id'] for r in only_new})} fights, "
              f"finishes {sum(r['outcome'] in sm.SUCCESS for r in only_new)}; found_via {{k: n}}:",
              {k: sum(r['found_via'] == k for r in only_new) for k in {r['found_via'] for r in only_new}})
        n2, f2, lo_n = labels_only(only_new)
        print(f"labels only, new fights alone: {n2} attempts, {f2} finishes")
        for f, (v, lo, hi) in lo_n.items():
            print(f"  {f:12s} x{v:.2f} ({lo:.2f}-{hi:.2f})")

        print("\n== 3. Frozen v0.8 (fit on old snapshot only) on the new fights = hold-out ==")
        m.D0.clear(); m.D0.update(m.round_d0(new_rows))
        beta = m.fit(old_rows, cards)
        preds = []
        for r in only_new:
            dur = sm.duration(r)
            pl = sm.predict(beta, m.x_at(r, min(sm.LANDMARK, dur)))
            segs = [((bb - a) / dur, sm.predict(beta, x)) for a, bb, x in m.segments(r)]
            preds.append((float(r["outcome"] in sm.SUCCESS), pl, segs, r))
        # baseline: always the old snapshot's finish rate (what v0.8's "average" would say)
        rate_old = np.mean([r["outcome"] in sm.SUCCESS for r in old_rows])
        base = [(a, rate_old, [(1.0, rate_old)] if False else [(w, rate_old) for w, _ in s], r) for a, _, s, r in preds]
        for tag, v in (("v0.8 frozen", preds), (f"old base rate {rate_old:.2f}", base)):
            bl, bt, ll = sm.forecast_scores(v)
            print(f"{tag:26s} Brier@2s {bl:.3f}  all-sec {bt:.3f}  logloss {ll:.3f}")
        # refit-on-all LOFO scores restricted to the same attempts
        sel = {(r["fight_id"], r["round"], r["video_time_start"]) for r in only_new}
        sub = [t for t in new_res["v0.8"] if (t[3]["fight_id"], t[3]["round"], t[3]["video_time_start"]) in sel]
        subb = [t for t in new_res["always the average"] if (t[3]["fight_id"], t[3]["round"], t[3]["video_time_start"]) in sel]
        for tag, v in (("refit LOFO (same attempts)", sub), ("LOFO average (same attempts)", subb)):
            bl, bt, ll = sm.forecast_scores(v)
            print(f"{tag:26s} Brier@2s {bl:.3f}  all-sec {bt:.3f}  logloss {ll:.3f}")
        d, ci = boot_diff(preds, base)
        print(f"frozen v0.8 minus old base rate @2s: {d:+.3f} 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        a, b = calib_fit(preds)
        print(f"calibration slope on new fights: b={b:.2f} a={a:+.2f} (n={len(preds)})")
        for lo, hi, n, mp, ob in sm.calibration_table(preds, edges=(0, .3, .5, .7, 1.0001)):
            print(f"  bin {lo:.1f}-{min(hi,1):.1f}: n={n:3d} predicted {mp:.2f} observed {ob:.2f}")
        y = np.array([a for a, _, _, _ in preds]); p = np.array([b_ for _, b_, _, _ in preds])
        from itertools import product
        pos, neg = p[y == 1], p[y == 0]
        auc = np.mean([(a > b_) + 0.5 * (a == b_) for a, b_ in product(pos, neg)])
        print(f"ROC-AUC of frozen v0.8 on new fights: {auc:.2f} ({int(y.sum())} finishes / {len(y)})")
        yo = np.array([a for a, _, _, _ in old_res['v0.8']]); po = np.array([b_ for _, b_, _, _ in old_res['v0.8']])
        auco = np.mean([(a > b_) + 0.5 * (a == b_) for a, b_ in product(po[yo == 1], po[yo == 0])])
        yn = np.array([a for a, _, _, _ in new_res['v0.8']]); pn = np.array([b_ for _, b_, _, _ in new_res['v0.8']])
        auca = np.mean([(a > b_) + 0.5 * (a == b_) for a, b_ in product(pn[yn == 1], pn[yn == 0])])
        print(f"ROC-AUC LOFO: old snapshot {auco:.2f}; all usable {auca:.2f}")


if __name__ == "__main__":
    main()
