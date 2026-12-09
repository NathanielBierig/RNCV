"""Grip recheck (2026-12-09): does v0.8b's separate figure-four weight earn its place?

    python research/model/grip_recheck.py <labels_at_v08_choice.csv> [--trial]
        (snapshot = git show f2ff138:phase3_labels/labels.csv, as in rerun_v07c_v08.py)

Owner ask (2026-12-09): "add a figure-four vs other two-hand grip term" to v0.8b. v0.8b ALREADY has one: grip_f4
(figure-four vs unlocked) and grip_other (palm-to-palm / gable / wrist pull vs unlocked) are separate weights, so
their gap is the figure-four-vs-other term. The question is therefore asked as a nested test:
  incumbent  v0.8b as published (rerun_v07c_v08.build("v0.8"): grip split free, deep keep 0.50)
  challenger v0.8b with ONE two-hand-lock weight: figure-four folded into grip_other (labels AND scenario cards),
             grip_f4 locked at x1.00 (prior mean 0, sd LOCK_SD). The deep-lock rule uses f4 + other, which the fold
             keeps; an unclear grip becomes 0.7 "two-hand lock" (0.5 + 0.2).
Protocol: exactly reports/rerun_v07c_v08.md (leave-one-fight-out on all usable attempts; Brier at 2 s on the attempts
labeled after v0.8 was chosen decides; 95% range from resampling whole fights 4,000 times). Rule (DECISIONS
2026-12-03, applied as written): the challenger (simpler) replaces v0.8b only if it is lower there AND the range
excludes zero; otherwise v0.8b stays. Extra scores are shown, never deciding.
Exploratory: the figure-four hint (OR 3.39, reports/prereg_analysis.md) came from these same labels.
Changes no model file and no default.
"""
import copy
import sys
import time

import numpy as np

import model_v07 as m
import refit_v08_all as R
import rerun_v07c_v08 as rr
import run_v07_coach as rc
import state_model as sm
from run_v03 import boot_diff

ORIG_ENCODE, ORIG_BUILD = m.encode, rr.build
I_F4, I_OTH = m.FEATS.index("grip_f4"), m.FEATS.index("grip_other")
MERGED_CARDS = None


def merged_encode(st, fat=0.0, dfat=0.0):
    x = ORIG_ENCODE(st, fat, dfat).copy()
    x[I_OTH] += x[I_F4]
    x[I_F4] = 0.0
    return x


def build(kind):
    """'v0.8' / 'v0.7c' / 'v0.8 (10-28)' as in rerun_v07c_v08; 'merged' = v0.8b with one two-hand-lock weight."""
    global MERGED_CARDS
    m.encode = ORIG_ENCODE
    ORIG_BUILD("v0.8" if kind == "merged" else kind)
    if rr.CARDS is not None and "_orig" not in globals():
        globals()["_orig"] = rr.CARDS
    rr.CARDS = globals().get("_orig", rr.CARDS)
    if kind == "merged":
        m.encode = merged_encode
        m.RIDGE_BY["grip_f4"] = rc.LOCK_SD
        rc.COACH.pop("grip_f4", None)
        rc.MU[2 + I_F4] = 0.0
        if MERGED_CARDS is None:
            MERGED_CARDS = copy.deepcopy(rr.CARDS)
            for c in MERGED_CARDS:
                f4 = float(c.get("grip_f4") or 0)
                c["grip_other"] = str(float(c.get("grip_other") or 0) + f4)
                c["grip_f4"] = "0"
        rr.CARDS = MERGED_CARDS


rr.build = build


def check_fold():
    """Quick asserts that the fold keeps the deep-lock sum and moves unclear grip to 0.7 other."""
    build("v0.8")
    sm.DEEP_TWO_ON_ONE_KEEP = 0.5
    for g in ("figure_four", "palm_to_palm", "unclear", ""):
        st = {"rnc_style": g, "choke_arm_position": "under_chin", "choking_hand_tucked": "True", "defender_two_on_one": "True"}
        a, b = ORIG_ENCODE(st), merged_encode(st)
        assert b[I_F4] == 0 and abs(b[I_OTH] - (a[I_F4] + a[I_OTH])) < 1e-12
        assert np.allclose(np.delete(a, [I_F4, I_OTH]), np.delete(b, [I_F4, I_OTH])), g
    assert abs(merged_encode({"rnc_style": "unclear"})[I_OTH] - 0.7) < 1e-12
    build("merged")
    assert all(float(c["grip_f4"]) == 0 for c in rr.CARDS) and rc.MU[2 + I_F4] == 0 and m.RIDGE_BY["grip_f4"] == rc.LOCK_SD
    assert m.encode is merged_encode
    build("v0.8")
    assert m.encode is ORIG_ENCODE and any(float(c.get("grip_f4") or 0) for c in rr.CARDS) and rc.MU[2 + I_F4] != 0
    print("fold checks passed", flush=True)


def weights(rows, kind):
    """Grip multipliers fitted on all usable attempts (information only; labeling is closed, the study has run)."""
    build(kind)
    sm.DEEP_TWO_ON_ONE_KEEP = 0.50
    beta, cov = rc.fit_cov(rows, rr.CARDS)
    out = []
    for f in ("grip_f4", "grip_other"):
        i = 2 + m.FEATS.index(f)
        se = cov[i, i] ** 0.5
        out.append(f"{f} x{np.exp(beta[i]):.2f} (80% {np.exp(beta[i] - 1.2816 * se):.2f}-{np.exp(beta[i] + 1.2816 * se):.2f})")
    print(f"  {kind:8s} " + "; ".join(out), flush=True)


def main():
    snap = sys.argv[1]
    raw = R.read(R.ROOT / "phase3_labels/labels.csv")
    rows = R.usable(raw)
    old = R.usable(R.read(snap))
    check_fold()

    if "--trial" in sys.argv:
        m.D0.clear(); m.D0.update(m.round_d0(rows))
        fights = sorted({r["fight_id"] for r in rows})
        for kind in ("v0.8", "merged"):
            build(kind); sm.DEEP_TWO_ON_ONE_KEEP = 0.50
            t0 = time.process_time()
            for fid in fights[:3]:
                m.fit([r for r in rows if r["fight_id"] != fid], rr.CARDS)
            dt = (time.process_time() - t0) / 3
            print(f"trial {kind}: {dt:.1f} CPU-s per fold, {len(fights)} folds -> about {dt * len(fights) / 60:.1f} CPU-min per model",
                  flush=True)
        return

    cur = {rr.KEY(r): r for r in rows}
    by_end = {(r["fight_id"], r["round"], r["video_time_end"]): r for r in rows}
    oldk = set()
    for o in old:
        q = cur.get(rr.KEY(o)) or by_end.get((o["fight_id"], o["round"], o["video_time_end"]))
        if q is not None:
            oldk.add(rr.KEY(q))
    newer = [r for r in rows if rr.KEY(r) not in oldk]
    newk = {rr.KEY(r) for r in newer}
    print(f"usable {len(rows)} attempts, {len({r['fight_id'] for r in rows})} fights, finishes {sum(r['outcome'] in sm.SUCCESS for r in rows)}; "
          f"old snapshot usable {len(old)} (matched {len(oldk)}); newer {len(newer)} from {len({r['fight_id'] for r in newer})} fights, "
          f"finishes {sum(r['outcome'] in sm.SUCCESS for r in newer)}", flush=True)
    grip_counts = {}
    for r in rows:
        g = sm.state_at(r, min(sm.LANDMARK, sm.duration(r))).get("rnc_style", "")
        g = "figure_four" if g == "figure_four" else "other two-hand" if g in m.OTHER_LOCKS else "unlocked" if g in sm.OPEN else "unclear/blank"
        grip_counts[g] = grip_counts.get(g, 0) + 1
    print(f"grip at the 2-s mark, all usable: {grip_counts}", flush=True)

    print("\n== Harness check: 2026-10-28 comparison on the old snapshot (keep 0.25; published 0.245 vs 0.249) ==", flush=True)
    m.D0.clear(); m.D0.update(m.round_d0(old))
    h8 = rr.lofo(old, "v0.8 (10-28)", 0.25)
    h7 = rr.lofo(old, "v0.7c", 0.25)
    rr.table("old snapshot", {"v0.8 as chosen 10-28": h8, "v0.7c": h7})
    rr.diffs("v0.8 (10-28) minus v0.7c", h8, h7)

    print("\n== All usable attempts, LOFO, keep 0.50 ==", flush=True)
    m.D0.clear(); m.D0.update(m.round_d0(rows))
    avg = (sm.leave_one_fight_out_base_rate(rows), None)
    sb = (rr.src_base(rows), None)
    v8 = rr.lofo(rows, "v0.8", 0.50)
    mg = rr.lofo(rows, "merged", 0.50)
    for label, keys in (("ALL usable", None), ("NEWER (labeled after v0.8 was chosen)", newk)):
        S = (lambda t: t) if keys is None else (lambda t: (rr.sub(t[0], keys), rr.sub(t[1], keys) if t[1] else None))
        print(f"\n######## {label} ########")
        rr.table(label, {"always the plain average": S(avg), "source-only baseline": S(sb),
                         "v0.8b (figure-four separate)": S(v8), "one two-hand-lock weight": S(mg)})
        print(" Rule: one-weight minus v0.8b (negative = the simpler model is better):")
        rr.diffs("one-weight minus v0.8b", S(mg), S(v8))
        rr.diffs("v0.8b minus source-only baseline", S(v8), S(sb))
        rr.diffs("v0.8b minus plain average", S(v8), S(avg))

    print("\n== Fitted grip multipliers on all usable attempts (information only) ==", flush=True)
    weights(rows, "v0.8")
    weights(rows, "merged")


if __name__ == "__main__":
    main()
