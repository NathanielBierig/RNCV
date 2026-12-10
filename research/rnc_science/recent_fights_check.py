"""EXPLORATORY (owner request 2026-12-09): H5 and H6 of PREREG A12 run on the fights first labeled on 2026-12-09.

NOT the A12 test. A12 counts only attempts saved after 7b4ce7f, and labeling is closed, so A12 can't run. These
fights were already inside every 2026-12-09 analysis that suggested H5 and H6 (the every-second hazard model, the
H4 counts, the figure-four table), so a result here is a subset check of seen data, not a clean test. No §8 verdict.

    python research/rnc_science/recent_fights_check.py           # prints only
    python research/rnc_science/recent_fights_check.py --real    # appends to reports/prereg_analysis.md (once)

Rules: "recent fights" = fight_ids not in labels.csv at commit d647452 (2026-12-07, the last label commit before
2026-12-09); they are listed in RECENT below, fixed from git before any fit. H5 = finish-hazard arm OR in
hazard_every_second.py (T1-T3, 1-s lag); H6 = Firth `success ~ figure_four + arm` with the H4 exclusions, one-arm
and unclear left out. No Brier (too few attempts).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hazard_every_second as H  # noqa: E402
import prereg_analysis as P  # noqa: E402
import prereg_secondary as S  # noqa: E402

HEADING = "## Exploratory: H5 and H6 on the fights first labeled on 2026-12-09 (not the A12 test)"


def recent_fights():
    old = subprocess.run(["git", "-C", str(P.ROOT), "show", "d647452:phase3_labels/labels.csv"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    import csv, io
    before = {r["fight_id"] for r in csv.DictReader(io.StringIO(old))}
    return {r["fight_id"] for _, r in S.load_real()} - before


def h6(rows):
    X, y = [], []
    for r in rows:
        if r["sub_type"] != "rnc" or r["outcome"] == "bell" or S.duration(r) < S.MIN_DUR or "excluded_" in r["notes"]:
            continue
        g, a = r["rnc_style_at_L"], {"under_chin": 1.0, "over_jaw": 0.0}.get(r["choke_arm_position"])
        if g not in ("figure_four", "palm_to_palm", "gable", "wrist_pull") or a is None:
            continue
        X.append([1.0, float(g == "figure_four"), a]); y.append(float(r["success"] == "True"))
    X, y = np.array(X), np.array(y)
    f = X[:, 1] == 1
    head = f"n = {len(y)}: figure-four finished {int(y[f].sum())}/{int(f.sum())}, other two-hand {int(y[~f].sum())}/{int((~f).sum())}."
    if len(y) < 4 or f.all() or (~f).all():
        return head + " Too few to fit."
    res = S.fit(X, y, ["i", "figure-four", "arm"])
    return head + f" Figure-four OR {S.fmt(*res[0][1:4])}; arm OR {S.fmt(*res[1][1:4])}."


def h5(rows):
    X, fin, esc, f = H.data(rows)
    n_att = len({(r["fight_id"], r["video_time_start"]) for r in rows if S.eligible_hazard(r) and P.code(r) is not None})
    head = f"{n_att} attempts, {int(fin.sum())} finishes, {len(X)} person-seconds."
    if fin.sum() < 2 or len(X) < 10:
        return head + " Too few to fit."
    res = S.fit(X, fin, P.NAMES[:5] + ["log t"])
    return head + f" Arm under the chin (current, 1 s earlier) finish-hazard OR {S.fmt(*res[0][1:4])}."


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    fights = recent_fights()
    rows = [r for _, r in S.load_real() if r["fight_id"] in fights]
    body = (f"Fights first labeled on 2026-12-09: {len(fights)} ({len(rows)} labeled rows).\n\n"
            f"- **H5 (every-second arm):** {h5(rows)}\n- **H6 (figure-four vs other two-hand grips):** {h6(rows)}\n\n"
            "These attempts were part of the data that suggested H5 and H6, so this is a subset check, not a clean test, "
            "and gets no §8 verdict. A12 itself can't run: labeling is closed.")
    print(body)
    if "--real" in sys.argv:
        path = P.ROOT / "reports/prereg_analysis.md"
        t = path.read_text(encoding="utf-8")
        if HEADING in t:
            raise SystemExit("Already in the report.")
        path.write_text(t.rstrip("\n") + "\n\n" + HEADING + "\n\n" + body + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
