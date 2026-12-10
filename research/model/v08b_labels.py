"""The label snapshot that finish model v0.8b is fit on (the app, explorer, replay and charts read it).

2026-12-10 refit (owner "Yes, start it now", via the coordinator): labels_v08b_2026-12-10b.csv is phase3_labels/labels.csv
after the 2026-12-10 corrections (commit 74adc90: Oliveira-Gamrot re-grade), minus the 6 duplicate rows (owner, 2026-12-10:
the random-subset copies of Figueiredo-Moreno R3 and Maia-Askren R3 are kept, their finish-list copies and the second
Poirier-Saint Denis R1 row are dropped): 148 unique attempts, 142 usable. labels_v08b_2026-12-10.csv is labels.csv at
labeling close (commit d7b7b20) with the duplicates still in (148 usable).
The earlier 116-attempt (60-fight) fit used labels_v08b.csv (phase3_labels/labels.csv as of commit 7f2d9d9^,
2026-12-09); set SNAPSHOT back to it to restore that fit. Both are kept as files so they survive any history rewrite.
"""
import csv
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "labels_v08b_2026-12-10b.csv"
SNAPSHOT_148 = Path(__file__).resolve().parent / "labels_v08b_2026-12-10.csv"  # 2026-12-10 morning fit, duplicates in
SNAPSHOT_116 = Path(__file__).resolve().parent / "labels_v08b.csv"   # the 2026-12-08 fit (backup)


def load():
    """Same filter as state_model.load(), applied to the v0.8b label snapshot."""
    with open(SNAPSHOT, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if "excluded_" not in r["notes"] and r["sub_type"] == "rnc"]
    return [r for r in rows if r["outcome"] != "bell"]
