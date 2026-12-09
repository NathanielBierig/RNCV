"""Pre-specified analyses that prereg_analysis.py never coded (PREREG.md §2, §7, A6, A7), coded on 2026-12-09
AFTER the primary result was seen. Their rules were fixed in PREREG; nothing here is tuned, no factor is added.

    python research/rnc_science/prereg_secondary.py             # self-test on SIMULATED data (default)
    python research/rnc_science/prereg_secondary.py --counts    # real data, sample sizes only (no fits, no outcomes)
    python research/rnc_science/prereg_secondary.py --real      # the single real run; appends to reports/prereg_analysis.md

What runs:
  1. §7 secondary: discrete-time hazard model (1-s bins; finish vs escape as competing outcomes; bell censored).
  2. A7, H4 grip ladder (figure-four 2 > palm-to-palm, gable, wrist pull 1 > one arm, short choke 0).
  3. §2 base rate from the random subset (found_via = random_fight; men's only per A1).
  4. Sensitivity (d): primary model + a selected-vs-random indicator (ADJUST_FOUND_VIA logic).
  5. A6 check: every analysis again without the fights in phase3_labels/labeling_queue_long.csv.
prereg_analysis.py is imported, not edited: the exclusions (`eligible`), codings (`code`), the Firth fit and the
profile CI are the primary script's own, so they can't drift.

READINGS where PREREG is not explicit (written down before the real run; each is flagged in the report):
  Hazard model (§7 secondary)
   R1  Sample = the primary model's sample plus the eligible `bell` rows (bell = censored, §3). Every other primary
       exclusion is kept (one_arm, shorter than L + 2 s = 4 s, excluded_ tags, missing / unclear factors, no clock).
       Cross-check: without the bell rows it must be exactly the primary n and finish count.
   R2  Time at risk starts at 4 s after attempt start: every eligible attempt is still going then by construction
       (§4), so earlier bins carry no information. 1-s bins [4,5), [5,6), ...; the attempt ends in the bin that holds
       its end time (duration = round clock if usable, else video times, as in the primary script).
   R3  "Finish vs escape as competing outcomes" = two cause-specific discrete-time hazard models on the same
       person-second data: finish hazard (escape ends time at risk) and escape hazard (finish ends time at risk).
       `escape` and `position_change` are both escapes (§3: both are failure). Bell = censored at its end.
       Each is a Firth logistic (as the primary) with 95% profile CIs, reported as odds ratios per second.
   R4  Same H1-H3 factors and round-time-left adjustment, all at their landmark (L = 2 s) values. The A2 option of
       time-varying covariates is not used ("same factors"). Baseline hazard = one log(seconds since start) term
       (PREREG names no baseline shape; one term keeps the model small).
   R5  The §8 rule is applied to the finish hazard as a label only; the confirmatory verdict is the primary model's.
  H4 (A7)
   R6  "Saved after 2026-11-01" = rows not in labels.csv at commit f0465f1 (2026-11-01 14:11, the last label commit
       of that day; it holds exactly 75 rows, A7's "75 earlier attempts"). All 75 survive as current rows 0-74 in
       file order (two Poirier-Saint Denis rows had their round corrected later, same video times). So H4 uses rows
       75 and on (FIRST_NEW_ROW).
   R7  H4 model: success ~ grip rank + arm under the chin (H1 coding), nothing else (A7 names only these). one_arm
       stays in at rank 0 (A7 puts it on the ladder, although §3 drops it from the primary model). Unclear or blank
       grip or arm = left out. Other exclusions as the primary: bell, shorter than 4 s, excluded_ tags, and
       non-RNC rows (sub_type != rnc). No round clock is needed (no time-left term).
  Base rate (§2)
   R8  Finish rate per attempt = success / all labeled RNC attempts in random_fight rows (bell counts as not a
       finish; no landmark exclusions, since the base rate is about all attempts). Exact (Clopper-Pearson) 95%
       interval, which ignores clustering within fights.
  Sensitivity (d)
   R9  prereg_analysis.ADJUST_FOUND_VIA = True on the imported module: indicator 1 = finish_list or candidate_round
       ("selected"), 0 = random_fight. If no eligible random rows remain, it is reported as not estimable.
  A6 check
   R10 Drop every row whose fight_id is in labeling_queue_long.csv (whole fights, whatever their found_via).
       Includes a refit of the primary model on that subset; the primary result itself is unchanged.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prereg_analysis as P  # noqa: E402

ROOT = P.ROOT
L, MIN_DUR = P.L, P.MIN_DUR
FIRST_NEW_ROW = 75                       # R6: rows 0-74 were saved by 2026-11-01 (commit f0465f1)
RANK = {"figure_four": 2, "palm_to_palm": 1, "gable": 1, "wrist_pull": 1, "one_arm": 0, "short_choke": 0}
HEADING = "## Pre-specified analyses coded after the primary result was seen (2026-12-09)"
FAIL = {"escape", "position_change"}


def fmt(b, lo, hi):
    e = lambda v: "inf" if v == math.inf else ("0" if v == -math.inf else f"{math.exp(v):.2f}")
    return f"{math.exp(b):.2f} [{e(lo)}, {e(hi)}]"


def duration(r):
    clock = r["attempt_start_s"] and r["attempt_end_s"] and "compilation" not in r["notes"] and "clock_unreliable" not in r["notes"]
    a, b = ("attempt_start_s", "attempt_end_s") if clock else ("video_time_start", "video_time_end")
    return float(r[b]) - float(r[a])


def eligible_hazard(r):
    """R1: the primary eligibility, except that bell rows stay in (censored)."""
    if r["outcome"] != "bell":
        return P.eligible(r)
    return P.eligible({**r, "outcome": "censored"})


def fit(X, y, names, pred=None):
    """Firth fit + profile CIs for every non-intercept column. pred: {col: +1/-1} for the §8 label."""
    beta, pl = P.firth(X, y)
    out = []
    for j in range(1, X.shape[1]):
        lo, hi = P.profile_ci(X, y, j, beta, pl)
        lab = ""
        if pred and j in pred:
            d = pred[j]
            lab = ("CI excludes 1, predicted direction" if (d > 0 and lo > 0) or (d < 0 and hi < 0) else
                   "CI excludes 1, opposite direction" if (d > 0 and hi < 0) or (d < 0 and lo > 0) else "inconclusive")
        out.append((names[j], beta[j], lo, hi, lab))
    return out


# ---------------- 1. hazard model ----------------
def hazard_data(rows):
    """Person-second rows. Returns X (intercept, H1, H2, H3, time left, log t), finish/escape indicators, attempt info."""
    X, fin, esc, info = [], [], [], []
    for r in rows:
        if not eligible_hazard(r):
            continue
        x = P.code(r)
        if x is None:
            continue
        dur = duration(r)
        last = int(math.floor(dur))                         # the bin [last, last+1) holds the end
        kind = "finish" if r["success"] == "True" else ("bell" if r["outcome"] == "bell" else "escape")
        info.append(kind)
        for t in range(int(MIN_DUR), last + 1):
            X.append(list(x[:5]) + [math.log(t + 0.5)])
            end = t == last
            fin.append(float(end and kind == "finish"))
            esc.append(float(end and kind == "escape"))
    return np.array(X), np.array(fin), np.array(esc), info


def hazard(rows):
    X, fin, esc, info = hazard_data(rows)
    names = P.NAMES[:5] + ["log seconds since start"]
    hdr = (f"Attempts {len(info)} ({info.count('finish')} finishes, {info.count('escape')} escapes, "
           f"{info.count('bell')} bell = censored); {len(X)} person-seconds at risk from 4 s.")
    return hdr, fit(X, fin, names, P.PRED), fit(X, esc, names)


def hazard_md(rows):
    hdr, f, e = hazard(rows)
    out = [hdr, "", "| Term | Finish hazard OR per second [95% profile CI] | §8 rule on finish hazard (label only) | Escape hazard OR per second [95% profile CI] |",
           "|---|---|---|---|"]
    for (n, b, lo, hi, lab), (_, b2, lo2, hi2, _) in zip(f, e):
        out.append(f"| {n} | {fmt(b, lo, hi)} | {lab or '—'} | {fmt(b2, lo2, hi2)} |")
    return "\n".join(out)


# ---------------- 2. H4 grip ladder ----------------
def h4_design(rows):
    X, y = [], []
    for i, r in rows:
        if i < FIRST_NEW_ROW or r["sub_type"] != "rnc":
            continue
        if r["outcome"] == "bell" or duration(r) < MIN_DUR or "excluded_" in r["notes"]:
            continue
        rank = RANK.get(r["rnc_style_at_L"])
        arm = {"under_chin": 1.0, "over_jaw": 0.0}.get(r["choke_arm_position"])
        if rank is None or arm is None:
            continue
        X.append([1.0, float(rank), arm]); y.append(float(r["success"] == "True"))
    return np.array(X), np.array(y)


def h4_md(rows):
    X, y = h4_design(rows)
    by = {k: (int(((X[:, 1] == k)).sum()), int(y[X[:, 1] == k].sum())) for k in (0, 1, 2)}
    res = fit(X, y, ["intercept", "H4 grip rank (per step)", "arm under the chin (held fixed)"], {1: +1})
    n, b, lo, hi, lab = res[0]
    verdict = {"CI excludes 1, predicted direction": "SUPPORTED", "CI excludes 1, opposite direction": "CONTRADICTED"}.get(lab, "inconclusive")
    return (f"n = {len(y)} new attempts, {int(y.sum())} finishes. Finishes / attempts by rank: "
            f"0 (one arm, short choke) {by[0][1]}/{by[0][0]}; 1 (palm-to-palm, gable, wrist pull) {by[1][1]}/{by[1][0]}; "
            f"2 (figure-four) {by[2][1]}/{by[2][0]}.\n\n"
            f"| Term | Odds ratio [95% profile CI] | Verdict (§8) |\n|---|---|---|\n"
            f"| H4 grip rank, per step | {fmt(b, lo, hi)} | **{verdict}** |\n"
            f"| arm under the chin (held fixed) | {fmt(*res[1][1:4])} | adjustment |")


# ---------------- 3. base rate ----------------
def base_rate_md(rows):
    rr = [r for _, r in rows if r["found_via"] == "random_fight" and r["sub_type"] == "rnc"]
    k, n = sum(r["success"] == "True" for r in rr), len(rr)
    if n == 0:
        return "No random-subset attempts in this subset."
    lo = beta_dist.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(0.975, k + 1, n - k) if k < n else 1.0
    fights = len({r["fight_id"] for r in rr})
    return f"{k} finishes in {n} RNC attempts from {fights} fights: **{100*k/n:.0f}%** (exact 95% interval {100*lo:.0f}%–{100*hi:.0f}%)."


# ---------------- 4. sensitivity (d) ----------------
def sens_d_md(rows):
    P.ADJUST_FOUND_VIA = True
    try:
        X, y, g = P.design([r for _, r in rows])
    finally:
        P.ADJUST_FOUND_VIA = False
    n_rand = int((X[:, 5] == 0).sum()) if len(X) else 0
    if n_rand == 0 or n_rand == len(X):
        return f"n = {len(y)}; {n_rand} eligible random-fight attempts: the indicator is constant, **not estimable**."
    res = fit(X, y, P.NAMES[:5] + ["selected (finish list / candidate round) vs random"], P.PRED)
    parts = [f"{n.split(' ')[0]} OR {fmt(b, lo, hi)} {P.verdict(j, lo, hi)}" for j, (n, b, lo, hi, _) in enumerate(res[:3], start=1)]
    sel = res[4]
    return (f"n = {len(y)} ({n_rand} from random fights): " + "; ".join(parts) +
            f"; selected-vs-random OR {fmt(*sel[1:4])}.")


def primary_md(rows):
    X, y, g = P.design([r for _, r in rows])
    res = fit(X, y, P.NAMES, P.PRED)
    return (f"n = {len(y)}, {int(y.sum())} finishes: " +
            "; ".join(f"{n.split(' ')[0]} OR {fmt(b, lo, hi)} {P.verdict(j, lo, hi)}" for j, (n, b, lo, hi, _) in enumerate(res[:3], start=1)))


# ---------------- data, counts, report ----------------
def long_fights():
    return {r["fight_id"] for r in csv.DictReader(open(ROOT / "phase3_labels/labeling_queue_long.csv", encoding="utf-8"))}


def counts(rows):
    """Sample sizes only: no fits and no outcomes."""
    lf = long_fights()
    for label, sub in (("all", rows), ("A6 (without long-control fights)", [(i, r) for i, r in rows if r["fight_id"] not in lf])):
        Xh, _, _, info = hazard_data([r for _, r in sub])
        Xp, _, _ = P.design([r for _, r in sub])
        X4, _ = h4_design(sub)
        P.ADJUST_FOUND_VIA = True
        Xd, _, _ = P.design([r for _, r in sub]); P.ADJUST_FOUND_VIA = False
        nr = sum(r["found_via"] == "random_fight" and r["sub_type"] == "rnc" for _, r in sub)
        print(f"[{label}] rows {len(sub)} | primary n {len(Xp)} | hazard attempts {len(info)} (bell {info.count('bell')}), "
              f"person-seconds {len(Xh)} | H4 n {len(X4)} | sens (d) n {len(Xd)}, random rows in it "
              f"{int((Xd[:, 5] == 0).sum()) if len(Xd) else 0} | base-rate attempts {nr}")


def report(rows, n_long):
    lf = long_fights()
    sub = [(i, r) for i, r in rows if r["fight_id"] not in lf]
    dropped = len({r["fight_id"] for _, r in rows} & lf)
    out = []
    for title, fn in (("1. Secondary: discrete-time hazard model (§7)", lambda s: hazard_md([r for _, r in s])),
                      ("2. H4 grip ladder (A7), attempts saved after 2026-11-01 only", h4_md),
                      ("3. Base finish rate from the random subset (§2)", base_rate_md),
                      ("4. Sensitivity (d): primary model + selected-vs-random indicator (side check only)", sens_d_md)):
        out += [f"### {title}", "", fn(rows), "", f"*A6 check, without the {dropped} long-control fights:*", "", fn(sub), ""]
    out += ["### 5. A6 check of the primary model (the primary result above is unchanged)", "",
            f"Without the {dropped} labeled fights listed in `labeling_queue_long.csv` ({n_long} rows dropped): " + primary_md(sub), ""]
    return "\n".join(out)


def load_real():
    rows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
    return list(enumerate(rows))


# ---------------- self-test ----------------
def simulate(n=300, seed=2):
    """Fake attempts with KNOWN effects.
    Hazard: per-second finish hazard logit = -3 + 1.0*arm + 0.5*legs - 0.8*two + 0.0*left - 0.2*log t (OR 2.72, 1.65, 0.45).
    Escape hazard logit = -2.5 - 0.5*arm. H4: success logit = -1.2 + 0.7*rank + 1.0*arm (OR 2.01 per step).
    Base rate: every 25th row is a random-fight row (its outcome follows the same hazard)."""
    rng = np.random.default_rng(seed)
    rows = []
    styles = {0: ["one_arm", "short_choke"], 1: ["palm_to_palm", "gable", "wrist_pull"], 2: ["figure_four"]}
    for i in range(n):
        arm, legs, two = rng.random() < 0.6, rng.random() < 0.6, rng.random() < 0.4
        start = rng.uniform(0, 290)
        rank = int(rng.integers(0, 3))
        if i < FIRST_NEW_ROW:            # old rows: H4 ignores them, so they carry an opposite grip effect as a trap
            rank_eff = -0.7
        else:
            rank_eff = 0.7
        p_h4 = 1 / (1 + math.exp(-(-1.2 + rank_eff * rank + 1.0 * arm)))
        h4_ok = rng.random() < p_h4
        # hazard process from 4 s
        t, kind = 4, None
        while kind is None:
            lt = math.log(t + 0.5)
            hf = 1 / (1 + math.exp(-(-3 + 1.0 * arm + 0.5 * legs - 0.8 * two - 0.2 * lt)))
            he = 1 / (1 + math.exp(-(-2.5 - 0.5 * arm)))
            u = rng.random()
            if u < hf:
                kind = "tap"
            elif u < hf + he:
                kind = "escape"
            elif start + t + 1 >= 300:
                kind = "bell"
            else:
                t += 1
        dur = t + rng.uniform(0.05, 0.95)
        random_fight = i % 25 == 0
        rows.append({"choke_arm_position": "under_chin" if arm else "over_jaw",
                     "control": rng.choice(["body_triangle", "two_hooks"]) if legs else rng.choice(["one_hook", "none"]),
                     "defender_two_on_one": str(two), "attempt_start_s": f"{start:.1f}", "attempt_end_s": f"{start + dur:.1f}",
                     "video_time_start": "0", "video_time_end": f"{dur:.1f}",
                     "outcome": kind, "success": str(kind == "tap"), "rnc_style_at_L": rng.choice(styles[rank]),
                     "notes": "", "camera_cut_flag": "none", "sub_type": "rnc",
                     "found_via": "random_fight" if random_fight else "finish_list", "attacker": f"A{rng.integers(60)}",
                     "fight_id": f"F{i // 2}", "_h4_ok": h4_ok})
    return rows


def selftest():
    rows = simulate()
    print("SELF-TEST on simulated data.\n")
    print("1. Hazard (true finish-hazard ORs: H1 2.72, H2 1.65, H3 0.45, time left 1.00; escape-hazard OR for H1 0.61):")
    print(hazard_md(rows), "\n")
    h4rows = [(i, {**r, "success": str(r["_h4_ok"]), "outcome": "tap" if r["_h4_ok"] else "escape"}) for i, r in enumerate(rows)]
    print("2. H4 (true OR per step 2.01 in new rows; old rows carry 0.50, and must be ignored):")
    print(h4_md(h4rows), "\n")
    print("3. Base rate (random rows):", base_rate_md(list(enumerate(rows))), "\n")
    print("4. Sensitivity (d):", sens_d_md(list(enumerate(rows))))
    print("   (d) with no random rows:", sens_d_md([(i, {**r, "found_via": "finish_list"}) for i, r in enumerate(rows)]))
    # cross-check R1 on simulated data: the hazard sample minus bell rows = the primary sample
    X, y, _ = P.design(rows)
    _, _, _, info = hazard_data(rows)
    assert len(info) - info.count("bell") == len(y) and info.count("finish") == int(y.sum()), "hazard sample drifted"
    print("\nCross-check passed: hazard sample minus bell rows = primary sample (n and finishes).")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--counts" in sys.argv:
        counts(load_real())
        return
    if "--real" in sys.argv:
        path = ROOT / "reports/prereg_analysis.md"
        txt0 = path.read_text(encoding="utf-8")
        if HEADING in txt0:
            raise SystemExit("Already run: the heading is in reports/prereg_analysis.md. These analyses run once.")
        rows = load_real()
        # R1 cross-check against the primary sample before anything is written
        X, y, _ = P.design([r for _, r in rows])
        _, _, _, info = hazard_data([r for _, r in rows])
        assert len(info) - info.count("bell") == len(y) and info.count("finish") == int(y.sum()), "hazard sample drifted"
        lf = long_fights()
        n_long = sum(r["fight_id"] in lf for _, r in rows)
        body = report(rows, n_long)
        path.write_text(txt0.rstrip("\n") + "\n\n" + HEADING + "\n\n" + body + "\n", encoding="utf-8")
        print(body)
        return
    selftest()


if __name__ == "__main__":
    main()
