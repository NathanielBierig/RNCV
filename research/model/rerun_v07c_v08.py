"""Issue #6: rerun finish models v0.7c and v0.8 on the newer labels, under rules fixed in advance.

    python research/model/rerun_v07c_v08.py <labels_at_v08_choice.csv>
        (snapshot = git show f2ff138:phase3_labels/labels.csv, the labels when v0.8 was chosen, 2026-10-27/28)

Rules fixed before running (docs/internal/DECISIONS.md 2026-12-03, owner choices 2026-12-07):
  - Score that decides: Brier at the 2-s mark, leave-one-fight-out (LOFO) on all usable attempts, read on the
    attempts labeled after v0.8 was chosen ("newer"). v0.7c replaces v0.8 only if it is lower there AND the 95% range
    of the difference (bootstrap by fight) excludes zero.
  - Extra scores (shown, never decide): Brier over every second, Brier 2 s before the outcome, log loss, slope, AUC.
  - Deep lock: both models use keep = 0.50 (owner 2026-12-03). v0.8 is also scored at 0.25 and 1.00; another value
    replaces 0.50 only by the same test. 0.70 is shown for information (owner idea), not a candidate.
PREREG A9 (no interim look at H1-H3 before labeling closes): this script reports forecast scores and unclear rates
only. It prints no fitted effect size (odds multiplier) for any detail and does not run the labels-only Firth fit.
Nothing is written to labels.csv, PREREG, FACTORS or the model files; v0.8 stays the code default.
"""
import copy
import csv
import math
import sys
from collections import Counter
from itertools import product

import numpy as np

import model_v07 as m
import refit_v08_all as R
import run_v07_coach as rc
import state_model as sm
from run_v03 import boot_diff

COACH0, RIDGE0 = copy.deepcopy(rc.COACH), copy.deepcopy(m.RIDGE_BY)
CARDS = None
KEY = lambda r: (r["fight_id"], r["round"], r["video_time_start"])


def build(kind):
    """Install a model from a clean state (rc.setup mutates COACH / RIDGE_BY, so restore them first)."""
    global CARDS
    rc.COACH.clear(); rc.COACH.update(COACH0)
    m.RIDGE_BY.clear(); m.RIDGE_BY.update(RIDGE0)
    if kind == "v0.7c":
        rc.setup(coach=True, lean=False)
    elif kind == "v0.8":                       # live definition: rc.LEAN_DROP (2026-12-08: body triangle, hooks, chin tucked, attacker fatigue locked at x1.00)
        rc.setup(coach=True, lean=True)
    elif kind == "v0.8 (10-28)":               # as chosen on 2026-10-28: hooks + chin only (for the harness check)
        saved = rc.LEAN_DROP, getattr(rc, "LOCK_SD", None)
        rc.LEAN_DROP = ("legs_hooks", "chin_tucked")
        if saved[1] is not None:
            rc.LOCK_SD = 0.05                  # the 10-28 recipe shrank them with prior sd 0.05
        try:
            rc.setup(coach=True, lean=True)
        finally:
            rc.LEAN_DROP = saved[0]
            if saved[1] is not None:
                rc.LOCK_SD = saved[1]
    sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
    sm.USE_FATIGUE = False
    if CARDS is None:
        CARDS = list(csv.DictReader(open(m.HERE / "priors_v07.csv", encoding="utf-8")))


def lofo(rows, kind, keep):
    """LOFO predictions. Returns (at2s, before_end) lists of (y, p, segs, row); before_end uses the state 2 s before
    the attempt ended (the tap / escape), or the start for attempts shorter than 2 s."""
    build(kind)
    sm.DEEP_TWO_ON_ONE_KEEP = keep
    print(f"   [{kind}, deep keep {sm.DEEP_TWO_ON_ONE_KEEP:.2f}, {len(rows)} attempts]", flush=True)
    a2, be = [], []
    for fid in sorted({r["fight_id"] for r in rows}):
        beta = m.fit([r for r in rows if r["fight_id"] != fid], CARDS)
        for r in rows:
            if r["fight_id"] == fid:
                dur, y = sm.duration(r), float(r["outcome"] in sm.SUCCESS)
                segs = [((bb - a) / dur, sm.predict(beta, x)) for a, bb, x in m.segments(r)]
                a2.append((y, sm.predict(beta, m.x_at(r, min(sm.LANDMARK, dur))), segs, r))
                be.append((y, sm.predict(beta, m.x_at(r, max(0.0, dur - 2.0))), segs, r))
    assert sm.DEEP_TWO_ON_ONE_KEEP == keep
    return a2, be


def frozen(old, new_only, kind, keep):
    """Fit once on the old snapshot, predict the newer attempts (a true hold-out; secondary view)."""
    build(kind)
    sm.DEEP_TWO_ON_ONE_KEEP = keep
    beta = m.fit(old, CARDS)
    out = []
    for r in new_only:
        dur = sm.duration(r)
        segs = [((bb - a) / dur, sm.predict(beta, x)) for a, bb, x in m.segments(r)]
        out.append((float(r["outcome"] in sm.SUCCESS), sm.predict(beta, m.x_at(r, min(sm.LANDMARK, dur))), segs, r))
    return out


fl = lambda r: 1.0 if r["found_via"] == "finish_list" else 0.0


def src_base(rows):
    """Held-out finish rate of the attempt's own source (finish-list vs other): the sampling-only yardstick."""
    out = []
    for fid in sorted({r["fight_id"] for r in rows}):
        tr = [r for r in rows if r["fight_id"] != fid]
        rate = {s: np.mean([r["outcome"] in sm.SUCCESS for r in tr if fl(r) == s]) for s in (0.0, 1.0)}
        for r in rows:
            if r["fight_id"] == fid:
                p = float(np.clip(rate[fl(r)], 0.02, 0.98))
                out.append((float(r["outcome"] in sm.SUCCESS), p, [(1.0, p)], r))
    return out


def sub(preds, keys):
    return [t for t in preds if KEY(t[3]) in keys]


def auc(preds):
    y = np.array([t[0] for t in preds]); p = np.array([t[1] for t in preds])
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a, b in product(pos, neg)]))


def allsec_diff(a, b):
    ka = {KEY(r): sum(w * (p - y) ** 2 for w, p in s) for y, _, s, r in a}
    kb = {KEY(r): sum(w * (p - y) ** 2 for w, p in s) for y, _, s, r in b}
    fights = sorted({k[0] for k in ka})
    dd = {f: [ka[k] - kb[k] for k in ka if k[0] == f] for f in fights}
    rng = np.random.default_rng(0)
    bs = [np.mean(sum((dd[f] for f in rng.choice(fights, len(fights))), [])) for _ in range(4000)]
    return float(np.mean(sum(dd.values(), []))), np.percentile(bs, [2.5, 97.5])


def fmt(d, ci):
    return f"{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def table(title, models):
    """models: {name: (at2s, before_end or None)}"""
    print(f"\n-- {title} --")
    print(f"{'model':34s} {'n':>4s} {'fin':>4s} {'Brier@2s':>9s} {'every-s':>8s} {'2s-before-end':>14s} {'logloss':>8s} {'slope':>6s} {'AUC':>5s}")
    for k, (a2, be) in models.items():
        bl, bt, ll = sm.forecast_scores(a2)
        bend = sm.forecast_scores(be)[0] if be else float("nan")
        try:
            sl = R.calib_fit(a2)[1] if be else float("nan")
        except Exception:
            sl = float("nan")
        print(f"{k:34s} {len(a2):4d} {int(sum(t[0] for t in a2)):4d} {bl:9.3f} {bt:8.3f} {bend:14.3f} {ll:8.3f} {sl:6.2f} {auc(a2):5.2f}")


def diffs(tag, a, b):
    """a minus b, both (at2s, before_end); before_end may be None for baselines (then compared to b's at2s)."""
    (a2, ae), (b2, bend) = a, b
    print(f"  {tag:42s} @2s {fmt(*boot_diff(a2, b2))}   every-s {fmt(*allsec_diff(a2, b2))}   "
          f"2s-before-end {fmt(*boot_diff(ae, bend if bend else b2))}")


def unclear_rates(rows, label):
    fields = [("choke_arm_position", "arm position", {"under_chin", "over_jaw"}),
              ("rnc_style", "grip", {"figure_four", "palm_to_palm", "gable", "wrist_pull"} | set(sm.OPEN)),
              ("control", "legs", {"body_triangle", "two_hooks", "one_hook", "none"}),
              ("defender_two_on_one", "two-on-one", {"True", "False"}),
              ("choking_hand_tucked", "hand hidden", {"True", "False"}),
              ("opponent_flattened", "flattened", {"True", "False"}),
              ("chin_tucked", "chin tucked", {"True", "False"})]
    print(f"\n-- unclear / blank at the 2-s mark and 2 s before the end, {label} ({len(rows)} attempts) --")
    print(f"{'detail':14s} {'unclear@2s':>11s} {'blank@2s':>9s} {'other@2s':>9s} {'unclear@end-2s':>15s} {'blank@end-2s':>13s}")
    for k, name, known in fields:
        c2 = Counter(); ce = Counter()
        for r in rows:
            dur = sm.duration(r)
            for t, c in ((min(sm.LANDMARK, dur), c2), (max(0.0, dur - 2.0), ce)):
                v = sm.state_at(r, t).get(k, "")
                c["known" if v in known else "unclear" if v == "unclear" else "blank" if v == "" else "other"] += 1
        n = len(rows)
        pc = lambda c, s: f"{c[s]:3d} ({100 * c[s] / n:4.1f}%)"
        print(f"{name:14s} {pc(c2, 'unclear'):>11s} {pc(c2, 'blank'):>9s} {pc(c2, 'other'):>9s} {pc(ce, 'unclear'):>15s} {pc(ce, 'blank'):>13s}")
        oth = {sm.state_at(r, min(sm.LANDMARK, sm.duration(r))).get(k, "") for r in rows} - known - {"", "unclear"}
        if oth:
            print(f"    'other' values: {sorted(oth)}")


def main():
    snap = sys.argv[1]
    raw = R.read(R.ROOT / "phase3_labels/labels.csv")
    rows, dropped = R.usable(raw, why=True)
    old_raw = R.read(snap)
    old, old_dropped = R.usable(old_raw, why=True)

    print("== 1. Data check ==")
    print(f"current file: {len(raw)} rows, {len({r['fight_id'] for r in raw})} fights; usable {len(rows)} attempts, "
          f"{len({r['fight_id'] for r in rows})} fights, finishes {sum(r['outcome'] in sm.SUCCESS for r in rows)}")
    for r, why in dropped:
        print(f"  dropped: {r['attacker']} v {r['defender']} R{r['round']} -> {'; '.join(why)}")
    print(f"snapshot when v0.8 was chosen: {len(old_raw)} rows; usable {len(old)} attempts, {len({r['fight_id'] for r in old})} fights")
    # match old attempts to today's rows by start time; if a start was moved since, by (fight, round, end time)
    cur = {KEY(r): r for r in rows}
    by_end = {(r["fight_id"], r["round"], r["video_time_end"]): r for r in rows}
    match = {}
    for o in old:
        q = cur.get(KEY(o)) or by_end.get((o["fight_id"], o["round"], o["video_time_end"]))
        if q is not None:
            match[KEY(o)] = q
            if KEY(q) != KEY(o):
                print(f"  old attempt {KEY(o)} matched by end time; start moved {o['video_time_start']} -> {q['video_time_start']}")
    missing = [KEY(o) for o in old if KEY(o) not in match]
    print(f"old usable attempts found in today's file: {len(match)} of {len(old)}; missing: {missing}")
    cols = [c for c in old[0] if c in rows[0]]
    edited = [(KEY(o), [c for c in cols if match[KEY(o)][c] != o[c]]) for o in old
              if KEY(o) in match and any(match[KEY(o)][c] != o[c] for c in cols)]
    oldk = {KEY(q) for q in match.values()}
    print(f"old attempts edited since (still counted as old): {len(edited)}")
    for k, cs in edited:
        print(f"    {k}: {cs}")
    newer = [r for r in rows if KEY(r) not in oldk]
    newk = {KEY(r) for r in newer}
    oldf = {r["fight_id"] for r in old}
    print(f"newer attempts: {len(newer)} from {len({r['fight_id'] for r in newer})} fights "
          f"({sum(r['fight_id'] not in oldf for r in newer)} in fights new since then), finishes {sum(r['outcome'] in sm.SUCCESS for r in newer)}; "
          f"source {dict(Counter(r['found_via'] or '(blank)' for r in newer))}")
    print(f"source, all usable: {dict(Counter(r['found_via'] or '(blank)' for r in rows))}")
    pairs = (("dvalishvili", "malley"), ("orolbai", "musayev"), ("almeida", "lewis"), ("costa", "durden"))
    hits = [f"{r['attacker']} v {r['defender']} ({r['video_url']})" for r in raw
            if any(a in (r["attacker"] + r["defender"]).lower() and b in (r["attacker"] + r["defender"]).lower() for a, b in pairs)]
    print(f"new-fight test clips (NEW_TEST_FIGHTS.md) already in labels.csv: {hits or 'none'}")

    print("\n== 2. Harness check: the 2026-10-28 comparison on the old snapshot (keep 0.25) ==")
    m.D0.clear(); m.D0.update(m.round_d0(old))
    h8 = lofo(old, "v0.8 (10-28)", 0.25)
    h7 = lofo(old, "v0.7c", 0.25)
    table("old snapshot (published: v0.8 0.245, v0.7c 0.249, diff -0.004 [-0.008, 0.000])",
          {"v0.8 as chosen 10-28": h8, "v0.7c": h7})
    diffs("v0.8 (10-28) minus v0.7c", h8, h7)

    print("\n== 3. All usable attempts, LOFO ==")
    m.D0.clear(); m.D0.update(m.round_d0(rows))
    avg = (sm.leave_one_fight_out_base_rate(rows), None)
    sb = (src_base(rows), None)
    res = {}
    for kind, keep in (("v0.8", 0.50), ("v0.7c", 0.50), ("v0.8", 0.25), ("v0.7c", 0.25), ("v0.8", 1.00), ("v0.8", 0.70)):
        res[(kind, keep)] = lofo(rows, kind, keep)
    for label, keys in (("ALL usable", None), ("NEWER (labeled after v0.8 was chosen)", newk)):
        S = (lambda t: t) if keys is None else (lambda t: (sub(t[0], keys), sub(t[1], keys) if t[1] else None))
        print(f"\n######## {label} ########")
        table(label, {"always the plain average": S(avg), "source-only baseline": S(sb),
                      **{f"{k} keep {kp:.2f}": S(v) for (k, kp), v in res.items()}})
        print(" Model rule (keep 0.50 for both):")
        diffs("v0.7c minus v0.8", S(res[("v0.7c", 0.50)]), S(res[("v0.8", 0.50)]))
        print(" Same at keep 0.25 (old code value), for comparison:")
        diffs("v0.7c minus v0.8 (keep 0.25)", S(res[("v0.7c", 0.25)]), S(res[("v0.8", 0.25)]))
        print(" Against baselines (v0.8 keep 0.50):")
        diffs("v0.8 minus plain average", S(res[("v0.8", 0.50)]), S(avg))
        diffs("v0.8 minus source-only baseline", S(res[("v0.8", 0.50)]), S(sb))
        diffs("v0.7c minus source-only baseline", S(res[("v0.7c", 0.50)]), S(sb))
        print(" Deep lock (v0.8), each minus keep 0.50:")
        for kp in (0.25, 1.00, 0.70):
            diffs(f"keep {kp:.2f} minus keep 0.50" + (" (info only)" if kp == 0.70 else ""), S(res[("v0.8", kp)]), S(res[("v0.8", 0.50)]))
        fl_rows = lambda t: [q for q in t if fl(q[3]) == 1]
        print(f" AUC inside finish-list rows only: v0.8 {auc(fl_rows(S(res[('v0.8', 0.50)])[0])):.2f}, "
              f"v0.7c {auc(fl_rows(S(res[('v0.7c', 0.50)])[0])):.2f}  (n={len(fl_rows(S(res[('v0.8', 0.50)])[0]))})")
        for lo, hi, n, mp, ob in sm.calibration_table(S(res[("v0.8", 0.50)])[0], edges=(0, .3, .5, .7, 1.0001)):
            print(f"  v0.8 calibration bin {lo:.1f}-{min(hi, 1):.1f}: n={n:3d} predicted {mp:.2f} observed {ob:.2f}")

    print("\n== 4. Secondary: frozen fit on the old snapshot, scored on the newer attempts (keep 0.50) ==")
    f8 = frozen(old, newer, "v0.8", 0.50)
    f7 = frozen(old, newer, "v0.7c", 0.50)
    table("frozen hold-out", {"v0.8 frozen": (f8, None), "v0.7c frozen": (f7, None)})
    print(f"  v0.7c minus v0.8 @2s {fmt(*boot_diff(f7, f8))}")

    print("\n== 5. Unclear rates ==")
    unclear_rates(rows, "all usable")
    unclear_rates(newer, "newer")


if __name__ == "__main__":
    main()
