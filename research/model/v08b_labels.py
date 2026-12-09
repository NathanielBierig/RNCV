"""The 116 attempts (60 fights) that finish model v0.8b was fit on.

The spec's scores and the live explorer use these 116 attempts; newer labels include the new-fight test fights.
labels_v08b.csv is phase3_labels/labels.csv as of commit 7f2d9d9^ (2026-12-09), kept as a file so it survives
any history rewrite.
"""
import csv
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "labels_v08b.csv"


def load():
    """Same filter as state_model.load(), applied to the v0.8b label snapshot."""
    with open(SNAPSHOT, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if "excluded_" not in r["notes"] and r["sub_type"] == "rnc"]
    return [r for r in rows if r["outcome"] != "bell"]
