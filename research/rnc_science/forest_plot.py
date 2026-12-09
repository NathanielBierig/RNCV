"""Forest plot of the confirmatory results for docs/paper/FINAL_REPORT.md §6.1.

Every number is copied from reports/prereg_analysis.md (run once, 2026-12-09); nothing is refitted here.
Run: python research/rnc_science/forest_plot.py  ->  docs/media/forest_prereg.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

# (label, odds multiplier, low, high, kind) — kind: test / check / hint
ROWS = [
    ("H1 arm under the chin", 3.91, 1.46, 11.44, "test"),
    ("H2 strong legs", 0.64, 0.24, 1.64, "test"),
    ("H3 defender's two-on-one", 1.87, 0.70, 5.29, "test"),
    ("H4 grip ladder, per step (n = 51)", 6.58, 2.54, 22.92, "test"),
    ("H1, second-by-second model", 2.34, 1.11, 5.43, "check"),
    ("H1 without long-control fights (A6)", 2.96, 0.95, 9.72, "check"),
    ("Figure-four vs other two-hand grips", 3.39, 1.22, 9.92, "hint"),
    ("Arm followed every second", 2.87, 1.28, 7.63, "hint"),
]
STYLE = {
    "test": dict(color="#111111", mfc="#111111"),
    "check": dict(color="#888888", mfc="#888888"),
    "hint": dict(color="#888888", mfc="white"),
}
HEAD = {"test": "Pre-registered tests", "check": "Checks on H1", "hint": "Hints (same data, not a test)"}


def main():
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    y, ticks, labels, last = len(ROWS) + 3, [], [], None
    for label, est, lo, hi, kind in ROWS:
        if kind != last:
            y -= 0.6
            ax.annotate(HEAD[kind], (-0.02, y), xycoords=("axes fraction", "data"),
                        fontsize=9, fontweight="bold", va="center", ha="right", annotation_clip=False)
            y -= 0.9
            last = kind
        s = STYLE[kind]
        ax.plot([lo, hi], [y, y], color=s["color"], lw=2)
        ax.plot(est, y, "o", ms=7, color=s["color"], mfc=s["mfc"], mew=1.5)
        ax.text(40, y, f"×{est:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=8, va="center")
        ticks.append(y); labels.append(label)
        y -= 1
    ax.axvline(1, color="#cc3333", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 200)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_xticklabels(["×0.25", "×0.5", "×1", "×2", "×4", "×8", "×16"])
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(y + 0.3, len(ROWS) + 2.6)
    ax.set_xlabel("Odds multiplier for a finish (log scale; ×1 = no effect)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.minorticks_off()
    fig.tight_layout()
    out = ROOT / "docs" / "media" / "forest_prereg.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
