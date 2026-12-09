"""Sampling-source check for the v0.8 refit (see reports/refit_v08_all.md section 4).

    python research/model/refit_v08_source_check.py <old_labels.csv>      (old = git show 96b3e08:phase3_labels/labels.csv)

Finish-list rounds are picked for finishing (66% finish), candidate rounds for failed attempts (5%). Coding A is the
published one (every non-random row shares the sample intercept). Coding B gives finish-list rows their own intercept
and scores each held-out row WITH ITS OWN source flag (an earlier version of this check forgot that: m.lofo calls
sm.predict with sample=True for every row). Baselines: the plain average, and a held-out per-source finish rate.
"""
import sys
import numpy as np
import refit_v08_all as R
import state_model as sm, model_v07 as m
from run_v03 import boot_diff

cards = R.setup()
rows = R.usable(R.read(R.ROOT / "phase3_labels/labels.csv"))
old = R.usable(R.read(sys.argv[1]))
fl = lambda r: 1.0 if r["found_via"] == "finish_list" else 0.0
pub = sm.selected


def lofo_flag(rs, flag):
    out = []
    for fid in sorted({r["fight_id"] for r in rs}):
        beta = m.fit([r for r in rs if r["fight_id"] != fid], cards)
        for r in rs:
            if r["fight_id"] == fid:
                dur, s = sm.duration(r), bool(flag(r))
                pl = sm.predict(beta, m.x_at(r, min(sm.LANDMARK, dur)), sample=s)
                segs = [((bb - a) / dur, sm.predict(beta, x, sample=s)) for a, bb, x in m.segments(r)]
                out.append((float(r["outcome"] in sm.SUCCESS), pl, segs, r))
    return out


def lofo_src_base(rs):
    out = []
    for fid in sorted({r["fight_id"] for r in rs}):
        tr = [r for r in rs if r["fight_id"] != fid]
        rate = {s: np.mean([r["outcome"] in sm.SUCCESS for r in tr if fl(r) == s]) for s in (0.0, 1.0)}
        for r in rs:
            if r["fight_id"] == fid:
                p = float(np.clip(rate[fl(r)], 0.02, 0.98))      # clipped: a 0% rate would be a degenerate forecast
                out.append((float(r["outcome"] in sm.SUCCESS), p, [(1.0, p)], r))
    return out


for nm, rs in (("73 old", old), ("116 all", rows)):
    m.D0.clear(); m.D0.update(m.round_d0(rs))
    sm.selected = pub
    A = lofo_flag(rs, pub)
    sm.selected = fl
    B = lofo_flag(rs, fl)
    avg, sb = sm.leave_one_fight_out_base_rate(rs), lofo_src_base(rs)
    print(f"\n== {nm}: {len(rs)} attempts, {len({r['fight_id'] for r in rs})} fights; finish-list {int(sum(fl(r) for r in rs))}, "
          f"candidate/other {int(len(rs) - sum(fl(r) for r in rs))} ==")
    print(f"{'model':44s} {'Brier@2s':>9s} {'all-sec':>8s} {'logloss':>8s} {'slope':>6s}")
    for k, v in (("always the plain average", avg), ("held-out per-source rate (baseline)", sb),
                 ("A published coding", A), ("B source-aware coding (flag applied per row)", B)):
        bl, bt, ll = sm.forecast_scores(v)
        sl = R.calib_fit(v)[1] if k.startswith(("A", "B")) else float("nan")
        print(f"{k:44s} {bl:9.3f} {bt:8.3f} {ll:8.3f} {sl:6.2f}")
    for a, b, tag in ((B, avg, "B minus plain average"), (B, sb, "B minus per-source baseline"), (A, avg, "A minus plain average")):
        d, ci = boot_diff(a, b)
        print(f"  {tag:30s} @2s {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    # every-second skill for B vs the two baselines
    for b_, tag in ((avg, "plain average"), (sb, "per-source baseline")):
        ka = {(r["fight_id"], r["round"], r["video_time_start"]): sum(w * (p - y) ** 2 for w, p in s) for y, _, s, r in B}
        kb = {(r["fight_id"], r["round"], r["video_time_start"]): sum(w * (p - y) ** 2 for w, p in s) for y, _, s, r in b_}
        keys = list(ka); fights = sorted({k[0] for k in keys})
        dd = {f: [ka[k] - kb[k] for k in keys if k[0] == f] for f in fights}
        rng = np.random.default_rng(0)
        bs = [np.mean(sum((dd[f] for f in rng.choice(fights, len(fights))), [])) for _ in range(4000)]
        print(f"  B minus {tag:20s} every second {np.mean(sum(dd.values(), [])):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    from itertools import product
    y = np.array([a for a, _, _, _ in B]); p = np.array([b for _, b, _, _ in B])
    print(f"  AUC within finish-list rows only (B): {np.mean([(a > b) + .5 * (a == b) for a, b in product(p[(y == 1) & np.array([fl(r[3]) == 1 for r in B])], p[(y == 0) & np.array([fl(r[3]) == 1 for r in B])])]):.2f}")
    print(f"  AUC overall: A {np.mean([(a > b) + .5 * (a == b) for a, b in product(np.array([q[1] for q in A])[np.array([q[0] for q in A]) == 1], np.array([q[1] for q in A])[np.array([q[0] for q in A]) == 0])]):.2f}, "
          f"B {np.mean([(a > b) + .5 * (a == b) for a, b in product(p[y == 1], p[y == 0])]):.2f}")
