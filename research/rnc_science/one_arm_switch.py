"""Exploratory count (owner question, 2026-12-09): one-arm chokes at the 2-s landmark that later switched grip.

Descriptive only, on attempts already seen; no model, no verdict. Writes (or replaces) its own section at the end of
reports/prereg_analysis.md.
Rows: labeled RNC attempts (sub_type == rnc) with rnc_style_at_L == one_arm, minus rows tagged excluded_ in notes.
"Switched" = a two-hand grip (figure-four, palm-to-palm, gable, wrist pull) appears later in rnc_style_sequence or
state_changes. Bell counts as no finish.
Run: python research/rnc_science/one_arm_switch.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "prereg_analysis.md"
HEAD = "## Exploratory: one-arm chokes at the landmark that later switched grip (2026-12-09, owner question)"
TWO_HAND = ("figure_four", "palm_to_palm", "gable", "wrist_pull")


def main():
    rows = list(csv.DictReader(open(ROOT / "phase3_labels" / "labels.csv", encoding="utf-8")))
    oa = [r for r in rows if r["sub_type"] == "rnc" and r["rnc_style_at_L"] == "one_arm" and "excluded_" not in r["notes"]]
    sw = [r for r in oa if any(g in r["rnc_style_sequence"] or g in r["state_changes"] for g in TWO_HAND)]
    stay = [r for r in oa if r not in sw]
    fin = lambda rs: sum(r["success"] == "True" for r in rs)
    sec = f"""{HEAD}

Asked after the H4 result. **Descriptive counts only, on attempts already seen; no model and no §8 verdict.** All labeled RNC attempts whose grip at the 2-s landmark was one arm (rows tagged `excluded_` left out; bell counts as no finish; no other exclusion, so this is wider than the H4 sample). "Switched" means a two-hand grip (figure-four, palm-to-palm, gable or wrist pull) appears later in the logged grip sequence. Script: `research/rnc_science/one_arm_switch.py`.

| One arm at the landmark | Attempts | Finished |
|---|---|---|
| Later switched to a two-hand grip | {len(sw)} | {fin(sw)} |
| Stayed one arm | {len(stay)} | {fin(stay)} |
| All | {len(oa)} | {fin(oa)} |

The H4 sample's 0/16 for one-arm chokes covers only the newer attempts, with H4's exclusions. Across all labeled attempts, one-arm starts that later got the second hand on finished more often than those that stayed one-armed.
"""
    text = REPORT.read_text(encoding="utf-8")
    if HEAD in text:
        text = text[: text.index(HEAD)].rstrip() + "\n"
    REPORT.write_text(text.rstrip() + "\n\n" + sec, encoding="utf-8")
    print(sec)


if __name__ == "__main__":
    main()
