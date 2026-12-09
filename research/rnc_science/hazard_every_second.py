"""EXPLORATORY (owner decision 2026-12-09, made AFTER the landmark hazard model's results were seen): the §7 hazard
model with H1-H3 followed second by second from `state_changes` (PREREG A2 allows this in the hazard model only).
Not a confirmatory test and no §8 verdict: the same attempts' arm/legs/two-on-one effects were already seen.

    python research/rnc_science/hazard_every_second.py           # self-test on SIMULATED data (default)
    python research/rnc_science/hazard_every_second.py --real    # the single real run; appends to reports/prereg_analysis.md

RULES (written down before the real run):
  T1  Same attempts, exclusions, outcomes, 1-s bins from 4 s, cause-specific Firth logits, round time left and
      log-time baseline as the landmark hazard model (prereg_secondary.py R1-R5). Only H1-H3 change.
  T2  State in bin [t, t+1) = landmark value + every logged change with time <= t - 1 (a 1-s lag), so a change
      counts only once it was in place a full second before the bin. This keeps the end of the choke (arm sinking
      in as he taps, slipping over the jaw as he escapes) from leaking the outcome into its own predictor.
  T3  Changed values are coded as in the primary script (arm: under_chin 1 / over_jaw 0; legs: body_triangle,
      two_hooks 1 / one_hook, none 0; two-on-one True 1 / False 0). A change to `unclear` keeps the last known value.
  T4  Out-of-fight Brier score (per second, finish hazard): each fight is predicted by a model fitted without it
      (leave one fight out), for the landmark (2-s) model, this every-second model, and a constant (the training
      per-second finish rate). Difference every-second minus 2-s with a 95% bootstrap range over fights.
      This per-second Brier is NOT comparable with the finish model's Brier in docs/MODEL_SPEC.md (different unit,
      sample and model).
  T5  Also reported without the long-control fights (A6), as every analysis is.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prereg_analysis as P  # noqa: E402
import prereg_secondary as S  # noqa: E402

HEADING = "## Exploratory, decided after the results above: hazard model with the position followed every second (2026-12-09)"
CODES = {"choke_arm_position": (1, {"under_chin": 1.0, "over_jaw": 0.0}),
         "control": (2, {"body_triangle": 1.0, "two_hooks": 1.0, "one_hook": 0.0, "none": 0.0}),
         "defender_two_on_one": (3, {"True": 1.0, "False": 0.0})}


def changes(r):
    out = []
    for e in (r.get("state_changes") or "").split(">"):
        if ":" not in e:
            continue
        t, kv = e.split(":", 1)
        k, v = kv.split("=", 1)
        if k in CODES and v in CODES[k][1]:          # T3: unclear (or other) values are skipped = keep last value
            out.append((float(t), CODES[k][0], CODES[k][1][v]))
    return sorted(out)


def data(rows, every_second=True, lag=1.0):
    """Person-second rows: X (intercept, H1, H2, H3, time left, log t), finish, escape, fight id per row."""
    X, fin, esc, fid = [], [], [], []
    for r in rows:
        if not S.eligible_hazard(r):
            continue
        x0 = P.code(r)
        if x0 is None:
            continue
        ch = changes(r) if every_second else []
        last = int(math.floor(S.duration(r)))
        kind = "finish" if r["success"] == "True" else ("bell" if r["outcome"] == "bell" else "escape")
        for t in range(int(S.MIN_DUR), last + 1):
            x = list(x0[:5])
            for tc, j, v in ch:
                if tc <= t - lag:                     # T2: 1-s lag
                    x[j] = v
            X.append(x + [math.log(t + 0.5)])
            end = t == last
            fin.append(float(end and kind == "finish")); esc.append(float(end and kind == "escape"))
            fid.append(r["fight_id"])
    return np.array(X), np.array(fin), np.array(esc), np.array(fid)


def brier_cv(rows, n_boot=1000, seed=0):
    """T4: leave-one-fight-out per-second Brier for the 2-s, every-second and constant forecasts."""
    X2, y, _, f = data(rows, every_second=False)
    Xe, ye, _, fe = data(rows, every_second=True)
    assert (y == ye).all() and (f == fe).all()
    p2, pe, pc = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for g in np.unique(f):
        tr, te = f != g, f == g
        b2, _ = P.firth(X2[tr], y[tr]); be, _ = P.firth(Xe[tr], y[tr])
        p2[te] = 1 / (1 + np.exp(-X2[te] @ b2)); pe[te] = 1 / (1 + np.exp(-Xe[te] @ be)); pc[te] = y[tr].mean()
    fights = np.unique(f)
    per = {g: f == g for g in fights}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.where(per[g])[0] for g in rng.choice(fights, len(fights))])
        diffs.append(np.mean((pe[idx] - y[idx]) ** 2) - np.mean((p2[idx] - y[idx]) ** 2))
    s = lambda p: np.mean((p - y) ** 2)
    return s(p2), s(pe), s(pc), np.percentile(diffs, [2.5, 97.5]), len(fights), len(y)


def md(rows):
    X, fin, esc, f = data(rows)
    X2, _, _, _ = data(rows, every_second=False)
    moved = int((np.abs(X[:, 1:4] - X2[:, 1:4]).sum(axis=1) > 0).sum())
    names = P.NAMES[:5] + ["log seconds since start"]
    rf, re = S.fit(X, fin, names), S.fit(X, esc, names)
    out = [f"{len(X)} person-seconds from {len(np.unique(f))} fights; in {moved} of them the position differs from the 2-s state "
           "(after the 1-s lag).", "",
           "| Term (current position, 1 s earlier) | Finish hazard OR per second [95% profile CI] | Escape hazard OR per second [95% profile CI] |",
           "|---|---|---|"]
    for (n, b, lo, hi, _), (_, b2, lo2, hi2, _) in zip(rf, re):
        out.append(f"| {n} | {S.fmt(b, lo, hi)} | {S.fmt(b2, lo2, hi2)} |")
    b2s, bes, bc, (dlo, dhi), nf, ns = brier_cv(rows)
    out += ["", f"Out-of-fight Brier per second ({ns} seconds, {nf} fights, each predicted by a model that never saw it; "
            f"lower is better): every second **{bes:.4f}**, 2-s state **{b2s:.4f}**, constant rate {bc:.4f}. "
            f"Every second minus 2-s: {bes - b2s:+.4f} (95% range {dlo:+.4f} to {dhi:+.4f})."]
    return "\n".join(out)


def simulate(n=250, seed=3):
    """Arm can switch mid-attempt; the TRUE finish hazard follows the CURRENT arm (OR 3.0), legs OR 1.5, two-on-one 0.5."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        arm0, legs, two = rng.random() < 0.5, rng.random() < 0.6, rng.random() < 0.4
        switch = rng.uniform(3, 12) if rng.random() < 0.5 else None
        start = rng.uniform(0, 200)
        t, kind = 4, None
        while kind is None:
            arm = (not arm0) if switch is not None and t >= switch else arm0
            hf = 1 / (1 + math.exp(-(-3.2 + math.log(3) * arm + math.log(1.5) * legs + math.log(0.5) * two)))
            he = 1 / (1 + math.exp(-(-2.6)))
            u = rng.random()
            kind = "tap" if u < hf else ("escape" if u < hf + he else None)
            t += 0 if kind else 1
        dur = t + rng.uniform(0.05, 0.95)
        sc = f"{switch:.1f}:choke_arm_position={'over_jaw' if arm0 else 'under_chin'}" if switch is not None and switch < dur else ""
        rows.append({"choke_arm_position": "under_chin" if arm0 else "over_jaw", "control": "body_triangle" if legs else "none",
                     "defender_two_on_one": str(two), "attempt_start_s": f"{start:.1f}", "attempt_end_s": f"{start + dur:.1f}",
                     "video_time_start": "0", "video_time_end": f"{dur:.1f}", "outcome": kind, "success": str(kind == "tap"),
                     "rnc_style_at_L": "figure_four", "notes": "", "camera_cut_flag": "none", "sub_type": "rnc",
                     "found_via": "finish_list", "attacker": f"A{i}", "fight_id": f"F{i // 2}", "state_changes": sc})
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--real" in sys.argv:
        path = P.ROOT / "reports/prereg_analysis.md"
        txt0 = path.read_text(encoding="utf-8")
        if HEADING in txt0:
            raise SystemExit("Already run: the heading is in reports/prereg_analysis.md. This runs once.")
        rows = [r for _, r in S.load_real()]
        lf = S.long_fights()
        body = (md(rows) + f"\n\n*A6 check, without the long-control fights:*\n\n" + md([r for r in rows if r["fight_id"] not in lf]))
        path.write_text(txt0.rstrip("\n") + "\n\n" + HEADING + "\n\n" + body + "\n", encoding="utf-8")
        print(body)
        return
    rows = simulate()
    print("SELF-TEST on simulated data: true finish-hazard ORs for the CURRENT position: arm 3.00, legs 1.50, two-on-one 0.50.")
    print("The 2-s landmark model should show a weaker arm effect; the every-second model should recover ~3 and score a lower Brier.\n")
    X2, fin, _, _ = data(rows, every_second=False)
    r2 = S.fit(X2, fin, P.NAMES[:5] + ["log t"])
    print("2-s landmark model, arm:", S.fmt(*r2[0][1:4]))
    print(md(rows))


if __name__ == "__main__":
    main()
