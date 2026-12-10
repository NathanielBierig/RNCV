"""The label snapshot that finish model v0.8b is fit on (the app, explorer, replay and charts read it).

2026-12-10 refit (owner "Yes, start it now", via the coordinator; not yet approved as the published fit):
labels_v08b_2026-12-10.csv is phase3_labels/labels.csv at labeling close (commit d7b7b20), all labels.
The earlier 116-attempt (60-fight) fit used labels_v08b.csv (phase3_labels/labels.csv as of commit 7f2d9d9^,
2026-12-09); set SNAPSHOT back to it to restore that fit. Both are kept as files so they survive any history rewrite.
"""
import csv
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "labels_v08b_2026-12-10.csv"
SNAPSHOT_116 = Path(__file__).resolve().parent / "labels_v08b.csv"   # the 2026-12-08 fit (backup)


def load():
    """Same filter as state_model.load(), applied to the v0.8b label snapshot."""
    with open(SNAPSHOT, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if "excluded_" not in r["notes"] and r["sub_type"] == "rnc"]
    return [r for r in rows if r["outcome"] != "bell"]
