"""Save the app's trained back-attack detector to tools/app/detector_weights.json, so a fresh copy of the repo can run it.

    python -I tools/app/export_detector.py          (the clip venv; needs data/attempt_clf/feats_crop.npz, owner's laptop only)

Same fit as tools/app/serve.py at startup: detector v2 (research/attempt_clf/detector_v2.py), logistic regression on
the fighter-crop CLIP features with the past-context step, every labeled fight except those in the test pool.
The file holds only the learned numbers (about 2,000 weights + 1 intercept) and which fights were left out: no frames,
no features, nothing a clip can be rebuilt from. License: CC BY-NC 4.0, like the other derived data (LICENSING.md).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402

OUT = HERE / "detector_weights.json"


def main():
    pool = {p.name for p in serve.DEMOS.glob("*")} if serve.DEMOS.exists() else set()
    held_out = sorted({serve.fight_of(n) for n in pool} - {None})
    clf, _, n_fights = serve.train_detector(set(held_out))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=serve.ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({
        "what": "RNCV back-attack detector v2: logistic regression on CLIP ViT-B-32 (laion2b_s34b_b79k) fighter-crop "
                "features + past 2 s / 4 s means + change vs past 3 s, 2 frames per second. Inputs: tools/app/serve.py.",
        "license": "CC BY-NC 4.0, Nathaniel Bierig, RNCV (2026)",
        "built_at_commit": commit,
        "fights": n_fights,
        "held_out_fights": held_out,
        "coef": [round(float(x), 7) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 7),
    }))
    print(f"wrote {OUT.relative_to(serve.ROOT)}: {len(clf.coef_[0])} weights, {n_fights} fights, commit {commit}")


if __name__ == "__main__":
    main()
