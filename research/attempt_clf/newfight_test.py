"""Issue #22 step 1: the one clean new-fight test of the three near-goal vision parts, in a single run.

    python -I research/attempt_clf/newfight_test.py --dry-run     which attempts each part WOULD score and what is
                                                                  missing -> reports/newfight_test_dryrun.md.
                                                                  Computes no features, shows no labels, no scores.
    python -I research/attempt_clf/newfight_test.py --plumbing    pretend test on 3 frozen TRAINING fights (saved
                                                                  features only), to check the code runs end to end.
                                                                  Prints counts only; writes nothing in reports/.
    python -I research/attempt_clf/newfight_test.py --prep-features   all inputs for the test clips only: neck crops,
                                                                  their CLIP features, fighter-crop and whole-frame
                                                                  features. Counts only, no scores. Owner's go first.
    python -I research/attempt_clf/newfight_test.py --run-once    THE run. Exactly once -> reports/newfight_test.md.

Test fights = only the clips in the table of phase3_labels/NEW_TEST_FIGHTS.md. The real run refuses to start unless
every row there says Labeled = yes, every input exists (it never computes CLIP features itself), the choke-on light
has a freeze note, and reports/newfight_test.md does not exist yet (that file is the one-run lock).

Parts and their bars (fixed 2026-12-08, before any new-fight score was seen):
  arm position reader   arm_reader.py functions, unchanged (not run as a script: its --new would also score labeled
                        fights outside both lists). Train = arm_frozen_fights.txt fights only. Bar: kappa >= 0.40 and the
                        95% range of ROC-AUC above 0.50.
  flattened reader      clip_details_try.py "flattened" recipe, unchanged. Train = flattened_frozen_fights.txt fights
                        only. Same bar.
  choke-on light        frozen elsewhere (issue #18). This file only reads its output (contract: LIGHT_* below) and scores
                        it with the Part 3 definitions of reports/clip_choke_start.md. Bar (owner, 2026-12-08): at most
                        1.0 false positives per minute of no-choke footage, at least 50% of attempts caught, and the 95%
                        range of the per-second ROC-AUC above 0.50.
  In both readers, any attacker who appears in a test fight is dropped from training (as arm_reader.py --new does).

Checks (#22):
  1. False positives on ordinary footage: the light's false positives per minute (part of its bar). For the two readers
     it does not apply (owner, 2026-12-08): they only read an attempt that was already found.
  2. Camera angle (flattened): the same recipe on whole-frame features (clips_frame_try). Rule fixed now: if the whole
     frame's ROC-AUC on the test attempts is within 0.05 of the fighter crop's (or above it), the reader may be reading
     the camera shot rather than the posture.
  3. Detector start: detector v2 (as tools/mvp/detector_live.py: context features, LR C=0.5, ~2-s smoothing, the same
     on/off gate) trained on every non-test clip. Same rule as the existing pipeline score (tools/mvp/arm_demo.py,
     reports/arm_pipeline.md): detector start = onset of the first detection that overlaps [hand start, hand end];
     none -> attempt missed by the detector. Each reader then reads seconds 1-4 after the detector start: the arm
     reader from the video (pose -> neck crop -> CLIP, arm_demo.Eyes, 4 frames/s), the flattened reader from the
     fighter-crop features of the whole clip (clips_crop, 2 frames/s). The truth stays the hand label at 2 s after the
     hand start. Attempts with no readable frames in that window are counted, not scored. The detector often switches
     on well before the choke (15-60 s on three training fights), so this window can fall before the choke itself.
Already seen (owner decision 1 pending): the arm reader was scored once on Costa v Durden (commit f5e28fc). The run
reports the arm score with and without that clip.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/model"), str(ROOT / "research/attempt_clf"), str(ROOT / "tools/mvp")]

TABLE = ROOT / "phase3_labels/NEW_TEST_FIGHTS.md"
LABELS = ROOT / "phase3_labels/labels.csv"
ARM_FROZEN = ROOT / "research/attempt_clf/arm_frozen_fights.txt"
FLAT_FROZEN = ROOT / "research/attempt_clf/flattened_frozen_fights.txt"
CROPS = ROOT / "data/crops"
PAIR = ROOT / "data/attempt_clf/clips_crop"
FRAMES = ROOT / "data/attempt_clf/clips_frame_try"
REPORT = ROOT / "reports/newfight_test.md"
DRYRUN = ROOT / "reports/newfight_test_dryrun.md"
ALREADY_SEEN_ARM = {"q99_costa_durden.mp4"}
READER_FP_CHECK = "a"           # owner, 2026-12-08: not applicable to the two readers (b, not built, was the alternative)

# ---- Choke-on light contract (the frozen light, issue #18, must provide these; nothing here trains it) ----
LIGHT_FREEZE = ROOT / "research/attempt_clf/choke_light_freeze.json"
#   {"date": "YYYY-MM-DD", "recipe": "...", "train_fights": [fight_id, ...], "cutoff_on": x, "cutoff_off": x}
#   train_fights must not include any test fight. Cutoffs are fixed from the training fights.
LIGHT_DIR = ROOT / "data/attempt_clf/choke_light/frozen"
#   <clip>.npz per test clip (e.g. q35_rakhmonov_thompson.mp4.npz) with arrays over the WHOLE clip on a 1-s grid:
#   t (video seconds), score (smoothed light score), lit (0/1, the light's own on/off output with its two cutoffs).
LIGHT_BAR = {"fp_per_min": 1.0, "caught": 0.50}

# ---- Second clean new-fight test (#26, 2026-12-10): `--set 2` before or after the mode. Same parts, bars and code;
# its own table, report (= its own one-run lock) and light timelines. Test 1's files are never touched.
SET2 = "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1:sys.argv.index("--set") + 2] == ["2"]
if SET2:
    TABLE = ROOT / "phase3_labels/NEW_TEST_FIGHTS_2.md"
    REPORT = ROOT / "reports/newfight_test2.md"
    DRYRUN = ROOT / "reports/newfight_test2_dryrun.md"
    LIGHT_DIR = ROOT / "data/attempt_clf/choke_light/frozen2"
    ALREADY_SEEN_ARM = set()
LIGHT_MIN_RUN, NOCHOKE_BUF = 2, 3.0     # Part 3: 2-s minimum run; no-choke = outside every labeled row +/- 3 s
KAPPA_BAR, CAMERA_MARGIN = 0.40, 0.05


# ------------------------------------------------------------------------------------------------ helpers
def table(dropped=False):
    """[(clip, labeled_yes)] from NEW_TEST_FIGHTS.md. The Labeled cell is read by its first word (yes / no / check /
    dropped); dropped rows (no usable video) are not test clips and are left out unless dropped=True."""
    out = []
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([^`]+\.mp4)`\s*\|", line)
        if m:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            word = re.split(r"[\s:]+", cells[3].lower())[0] if len(cells) >= 4 else ""
            if word == "dropped" and not dropped:
                continue
            out.append((m.group(1), word == "yes") if not dropped else (m.group(1), word))
    return out


def light_clips():
    """Clips the choke-on light is scored on: every test clip in test 1; in set 2 only the rows whose last column
    ("Choke-on light scored") starts with yes (owner, 2026-12-10: the light's training attackers are left out)."""
    if not SET2:
        return {c for c, _ in table()}
    out = set()
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([^`]+\.mp4)`\s*\|", line)
        if m:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5 and cells[4].lower().startswith("yes"):
                out.add(m.group(1))
    return out


def frozen(path):
    return {x for x in path.read_text(encoding="utf-8").split("\n") if x}


def label_rows():
    return [r for r in csv.DictReader(open(LABELS, encoding="utf-8"))]


def row_key(r):
    return "|".join([r["fight_id"], r["round"], r["video_url"], r["video_time_start"]])


def clip_on_disk(name):
    import attempt_clf as ac
    return ac.clip_path(name).exists()


def masks(rows, key, test_clips, train_fights):
    """test = attempts in the test clips (never a frozen fight); train = frozen fights minus test attackers."""
    test = np.array([rows[k]["video_url"] in test_clips and rows[k]["fight_id"] not in train_fights for k in key])
    att = {rows[k]["attacker"] for k in key[test]}
    train = np.array([rows[k]["fight_id"] in train_fights and rows[k]["attacker"] not in att for k in key])
    return test, train


def score_reader(ar, rows, X, Xm, key, el, y, truth, test, train):
    """Per-attempt (fight, truth, score) on the test attempts, hand-given start (the frozen recipe)."""
    tr = train & (y >= 0) & (el >= 0)
    p = np.full(len(y), np.nan)
    p[test] = ar.train_and_score(X, Xm, y, tr, test)
    return ar.attempt_scores(rows, key, el, p, truth)


def fitted(ar, X, Xm, y, el, train):
    """The same model ar.train_and_score fits (crop + mirror, C, balanced), returned so it can read new frames."""
    tr = train & (y >= 0) & (el >= 0)
    m = ar.LogisticRegression(C=ar.C, max_iter=3000, class_weight="balanced")
    m.fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
    return m


def from_detector(ar, rows, truth, test_keys, start, model, kind):
    """(fight, truth, score) reading seconds 1-4 after the detector start; also (missed, unread) counts."""
    f, t, s, missed, unread = [], [], [], 0, 0
    eyes = None
    for k in test_keys:
        if truth.get(k, -1) < 0:
            continue
        if k not in start:
            missed += 1; continue
        lo, hi = start[k] + ar.WINDOW[0], start[k] + ar.WINDOW[1]
        clip = rows[k]["video_url"]
        if kind == "arm":
            import arm_demo
            import attempt_clf as ac
            eyes = eyes or arm_demo.Eyes()
            got = arm_demo.read_span(eyes, lambda x: float(model.predict_proba(x)[:, 1].mean()), ac.clip_path(clip), lo, hi)
            vals = [p for _, p in got]
        else:
            d = np.load(PAIR / f"{clip}.npz")
            w = (d["t"] >= lo) & (d["t"] <= hi)
            xm = d["Xm"] if "Xm" in d.files else d["X"]
            vals = list((model.predict_proba(d["X"][w])[:, 1] + model.predict_proba(xm[w])[:, 1]) / 2) if w.any() else []
        if not vals:
            unread += 1; continue
        f.append(rows[k]["fight_id"]); t.append(truth[k]); s.append(float(np.mean(vals)))
    return (np.array(f), np.array(t), np.array(s)), missed, unread


def judge(ar, f, t, s):
    """Score against the reader bar; handles tiny or one-class sets."""
    if len(t) == 0:
        return {"n": 0, "text": "no scoreable attempts"}
    if not 0 < t.sum() < len(t) or len(np.unique(f)) < 2:
        return {"n": len(t), "text": f"{len(t)} attempts, {len(np.unique(f))} fights, "
                f"{int(t.sum())} positive: too few or one class, no ranking score", "pass": False}
    m = ar.score_summary(f, t, s)
    m["pass"] = bool(m["kappa"] >= KAPPA_BAR and m["lo"] > 0.5)
    m["text"] = (f"{m['n']} attempts, {m['fights']} fights: ROC-AUC {m['auc']:.2f} (95% {m['lo']:.2f} to {m['hi']:.2f}), "
                 f"kappa {m['kappa']:.2f} (bar {KAPPA_BAR}) -> {'PASS' if m['pass'] else 'not passed'}")
    return m


# ------------------------------------------------------------------------------------------------ detector
def detector_starts(rows_list, test_clips, attempts):
    """{row_key: detector start} for the given attempt rows; detector trained on every clip outside test_clips."""
    import detector_v2 as d2
    import detector_live as dl
    from sklearn.linear_model import LogisticRegression
    X, y, fight, clip, _ = d2.load_features("_crop")
    names = np.load(ROOT / "data/attempt_clf/feats_crop.npz")["names"]
    test_fights = {r["fight_id"] for r in rows_list if r["video_url"] in test_clips}
    tr = np.array([names[c] not in test_clips for c in clip]) & ~np.isin(fight, list(test_fights))
    clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(d2.add_context(X, clip)[tr], y[tr])
    out, by = {}, {}
    for r in attempts:
        by.setdefault(r["video_url"], []).append(r)
    for name, rs in by.items():
        c = np.load(PAIR / f"{name}.npz")
        p = clf.predict_proba(d2.add_context(c["X"], np.zeros(len(c["t"]), int)))[:, 1]
        p = np.convolve(p, np.ones(5) / 5, mode="same")
        gate, onsets, was = dl.Gate(c["t"], p), [], False
        for now in c["t"]:
            on, _ = gate(now)
            if on and not was:
                onsets.append([now, None])
            if not on and was:
                onsets[-1][1] = now
            was = on
        if onsets and onsets[-1][1] is None:
            onsets[-1][1] = c["t"][-1]
        for r in rs:
            s, e = float(r["video_time_start"]), float(r["video_time_end"])
            hit = [a for a, b in onsets if a <= e and b >= s]
            if hit:
                out[row_key(r)] = hit[0]
    return out


# ------------------------------------------------------------------------------------------------ light
def light_runs(mask):
    """(start index, length) of runs of True."""
    runs, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            runs.append((i, j - i)); i = j
        else:
            i += 1
    return runs


def light_metrics(timelines, rows_by_clip):
    """Part 3 definitions. timelines: {clip: (t, score, lit)}; rows_by_clip: {clip: [label rows]} (all sub types)."""
    caught, n_att, fp, nochoke_s, pos, neg, fights = 0, 0, 0, 0.0, [], [], []
    for clip, (t, score, lit) in timelines.items():
        rs = rows_by_clip.get(clip, [])
        inside = np.zeros(len(t), bool)
        near = np.zeros(len(t), bool)
        for r in rs:
            s, e = float(r["video_time_start"]), float(r["video_time_end"])
            near |= (t >= s - NOCHOKE_BUF) & (t <= e + NOCHOKE_BUF)
            if r["sub_type"] == "rnc":
                n_att += 1
                w = (t >= s) & (t <= e)
                inside |= w
                if any(ln >= LIGHT_MIN_RUN for _, ln in light_runs(lit.astype(bool) & w)):
                    caught += 1
        free = ~near
        nochoke_s += free.sum()
        fp += sum(1 for _, ln in light_runs(lit.astype(bool) & free) if ln >= LIGHT_MIN_RUN)
        pos.append(score[inside]); neg.append(score[free]); fights.append(clip)
    out = {"attempts": n_att, "caught": caught / n_att if n_att else float("nan"),
           "fp_per_min": fp / (nochoke_s / 60) if nochoke_s else float("nan"), "nochoke_min": nochoke_s / 60}
    P, N = np.concatenate(pos) if pos else np.array([]), np.concatenate(neg) if neg else np.array([])
    if len(P) and len(N):
        out["auc"] = roc_auc_score(np.r_[np.ones(len(P)), np.zeros(len(N))], np.r_[P, N])
        rng, boot = np.random.default_rng(0), []
        for _ in range(2000):
            pick = rng.choice(len(fights), len(fights))
            pp = np.concatenate([pos[i] for i in pick]); nn = np.concatenate([neg[i] for i in pick])
            if len(pp) and len(nn):
                boot.append(roc_auc_score(np.r_[np.ones(len(pp)), np.zeros(len(nn))], np.r_[pp, nn]))
        out["lo"], out["hi"] = np.percentile(boot, [2.5, 97.5])
    out["pass"] = bool(out.get("lo", 0) > 0.5 and out["fp_per_min"] <= LIGHT_BAR["fp_per_min"]
                       and out["caught"] >= LIGHT_BAR["caught"])
    return out


def light_selftest():
    """Synthetic check of the light metric code (no footage, no model)."""
    t = np.arange(0, 120.0)
    lit = np.zeros(120); lit[20:24] = 1; lit[60:61] = 1; lit[90:93] = 1      # caught run, 1-s flicker, 3-s false positive
    score = lit * 0.8 + 0.1
    rows = [{"video_time_start": "18", "video_time_end": "30", "sub_type": "rnc"}]
    m = light_metrics({"x": (t, score, lit)}, {"x": rows})
    assert m["attempts"] == 1 and m["caught"] == 1.0, m
    assert abs(m["fp_per_min"] - 1 / ((120 - 19) / 60)) < 1e-9, m       # 19 s near the attempt (15..33)
    return m


# ------------------------------------------------------------------------------------------------ modes
def inventory():
    """What each part would score, from files on disk only (no features computed, no label values shown)."""
    tab = table()
    tests = {c for c, _ in tab}
    rows = label_rows()
    arm_old, flat_old = frozen(ARM_FROZEN), frozen(FLAT_FROZEN)
    light_frozen = LIGHT_FREEZE.exists()
    lines, lines_att, missing = [], [], []
    for clip, done in tab:
        rs = [r for r in rows if r["video_url"] == clip]
        att = [r for r in rs if r["sub_type"] == "rnc"]
        disk = clip_on_disk(clip)
        cd = CROPS / clip
        idx = list(csv.DictReader(open(cd / "index.csv", encoding="utf-8"))) if (cd / "index.csv").exists() else None
        feats = (cd / "feats.npz").exists()
        pair = (PAIR / f"{clip}.npz").exists()
        frame = (FRAMES / f"{clip}.npz").exists()
        light = (LIGHT_DIR / f"{clip}.npz").exists()
        keys = {row_key(r) for r in rs}
        stale = sum(1 for i in idx if i["row_key"] not in keys) if idx else 0
        lines.append(f"| `{clip}` | {'yes' if done else 'no'} | {'yes' if disk else '**no**'} | {len(att)} | "
                     f"{'-' if idx is None else len(idx)}{' (+feats)' if feats else ''} | {'yes' if pair else 'no'} | "
                     f"{'yes' if frame else 'no'} | {'yes' if light else 'no'} | {stale} |")
        if not done: missing.append(f"labels: `{clip}` not marked Labeled = yes")
        if not disk: missing.append(f"video: `{clip}` is not on disk")
        for r in att:
            s, k = float(r["video_time_start"]), row_key(r)
            if idx is not None:
                n = sum(1 for i in idx if i["row_key"] == k and 1.0 <= float(i["t"]) - s <= 4.0)
            else:
                n = 0
            frozen_hit = [p for p, old in (("arm", arm_old), ("flattened", flat_old)) if r["fight_id"] in old]
            lines_att.append(f"| `{clip}` | {s:.2f} | {n} | {'yes' if pair else 'no'} | "
                             f"{'already scored once (arm)' if clip in ALREADY_SEEN_ARM else ''}"
                             f"{' IN A FROZEN LIST: ' + ', '.join(frozen_hit) if frozen_hit else ''} |")
    return tab, tests, lines, lines_att, missing, light_frozen


def dry_run():
    tab, tests, lines, lines_att, missing, light_frozen = inventory()
    rows = label_rows()
    arm_old, flat_old = frozen(ARM_FROZEN), frozen(FLAT_FROZEN)
    others = sorted({r["video_url"] for r in rows if r["video_url"] not in tests
                     and r["fight_id"] not in arm_old | flat_old})
    flat_only = sorted({r["video_url"] for r in rows if r["fight_id"] in flat_old - arm_old})
    arm_only = sorted({r["video_url"] for r in rows if r["fight_id"] in arm_old - flat_old})
    nfeat = sum(1 for d in CROPS.iterdir() if (d / "index.csv").exists() and not (d / "feats.npz").exists()) \
        if CROPS.exists() else 0
    text = "\n".join([
        f"# {'Second new-fight test (#26)' if SET2 else 'New-fight test'}: dry run (no scores)", "",
        f"Generated by `research/attempt_clf/newfight_test.py{' --set 2' if SET2 else ''} --dry-run`. "
        "Lists what the one clean run would score. "
        "No features were computed, no label values or scores are shown.", "",
        f"## Test clips (`{TABLE.relative_to(ROOT).as_posix()}`)", "",
        "| Clip | Labeled | Video on disk | RNC attempts labeled | Neck crops | Fighter-crop features | "
        "Whole-frame features | Light timeline | Crops with stale keys |",
        "|---|---|---|---|---|---|---|---|---|", *lines, "",
        "## Attempts each part would score today", "",
        "Arm and flattened readers score every attempt below that has crops / features in seconds 1-4 and a label "
        "at 2 s. The light scores every second of these clips: "
        + ", ".join(f"`{c}`" for c in sorted(light_clips() & tests)) + ".", "",
        "| Clip | Hand start (s) | Neck crops in s 1-4 | Fighter-crop features | Note |", "|---|---|---|---|---|",
        *(lines_att or ["| (none yet) | | | | |"]), "",
        "## Left out on purpose", "",
        "Labeled fights in neither frozen list nor the test table (not trained on, not scored in this run): "
        + ", ".join(f"`{c}`" for c in others) + ".", "",
        "Training data for one reader only (never scored): flattened reader only: "
        + (", ".join(f"`{c}`" for c in flat_only) or "none") + "; arm position reader only: "
        + (", ".join(f"`{c}`" for c in arm_only) or "none") + ".", "",
        "## Bars and decisions (fixed 2026-12-08, before any new-fight score)", "",
        f"- Arm position reader and flattened reader: kappa at least {KAPPA_BAR} and the 95% range of ROC-AUC above 0.50.",
        f"- Choke-on light (owner, 2026-12-08): at most {LIGHT_BAR['fp_per_min']} false positives a minute of no-choke "
        f"footage, at least {LIGHT_BAR['caught']:.0%} of attempts caught (a lit run of 2 s or more inside the attempt), "
        "and the 95% range of the per-second ROC-AUC above 0.50. No-choke footage here = the whole test clip outside "
        "every labeled row +/- 3 s (every attempt in these clips is labeled, so no watched-stretch limit is needed).",
        "- Light runs are counted on the 1-s grid: 2 lit grid seconds (a 1-s span) count as a run. Part 3 needed a 2-s "
        "span, so the light's numbers here are not comparable with Part 3's 1.1/min and 59%. The freeze "
        "(`choke_light_freeze.json`) was calibrated with this same counting, so freeze and test agree; it is not changed.",
        "- Camera check: whole frame within 0.05 ROC-AUC of the fighter crop (or above) -> may read the camera shot.",
        "- Detector start: the existing pipeline rule (`tools/mvp/arm_demo.py`), detector trained on non-test clips.",
        "- Reader false positives on ordinary footage (owner, 2026-12-08): not applicable. The two readers only read an "
        "attempt that was already found; false positives are measured on the light (and the detector).",
        "- **Pending (owner):** the arm score headline with or without the already-seen Costa v Durden attempt "
        "(both are printed).", "",
        "## Still missing", "",
        *[f"- {m}" for m in missing],
        f"- choke-on light freeze note `{LIGHT_FREEZE.relative_to(ROOT).as_posix()}`: "
        f"{'present' if light_frozen else 'missing (issue #18)'}",
        f"- neck-crop folders with no CLIP features yet (any clip): {nfeat}", "",
        "Dropped from the test (no usable video): "
        + (", ".join(f"`{c}`" for c, w in table(dropped=True) if w == "dropped") or "none") + ".", "",
        "## Prep before the run (after labeling; each needs the owner's go, CPU times are estimates on the busy laptop)",
        "",
        "| Step | Command | Makes | CPU (estimate) |", "|---|---|---|---|",
        "| 1. Neck crops, their CLIP features, fighter-crop and whole-frame features (test clips with attempts only) | "
        "`newfight_test.py --prep-features` | `data/crops/<clip>/`, `data/attempt_clf/clips_crop/`, "
        "`data/attempt_clf/clips_frame_try/` | 15-35 min a clip, about 1-2.5 h for 4 clips |",
        "| 2. Choke-on light | issue #18 (other chat) | freeze note + `data/attempt_clf/choke_light/frozen/<clip>.npz` "
        "for every test clip, whole clip (including the ones with no attempt) | owned by #18 |",
        "| 3. The run | `newfight_test.py --run-once` | `reports/newfight_test.md` (once) | about 15-30 min |",
        "",
        "**Do not run `attempt_clf.py` or `clip_details_try.py --extract-frames` as scripts for this:** after extracting "
        "they print cross-validated scores that would include the test attempts. `--prep-features` calls only their "
        "extraction functions, for test clips only. Run heavy steps one at a time, at BelowNormal priority.", "",
        "**Expect a weak detector-start result:** on three training fights the detector switched on 15-60 s before the "
        "hand-labeled start, so seconds 1-4 after it often fall before the choke. This is the same rule as the existing "
        "pipeline score (`reports/arm_pipeline.md`), so the two stay comparable.", ""])
    DRYRUN.write_text(text, encoding="utf-8")
    print(text)


def plumbing():
    """Pretend test on 3 frozen training fights. Counts only."""
    import arm_reader as ar
    import clip_details_try as cdt
    print("light metric self-test:", light_selftest())
    arm_old, flat_old = frozen(ARM_FROZEN), frozen(FLAT_FROZEN)
    rows_list = label_rows()
    clips = sorted({r["video_url"] for r in rows_list if r["fight_id"] in arm_old & flat_old and r["sub_type"] == "rnc"
                    and (CROPS / r["video_url"] / "feats.npz").exists() and (PAIR / f"{r['video_url']}.npz").exists()
                    and clip_on_disk(r["video_url"])})
    fake = set(clips[:3])
    fake_fights = {r["fight_id"] for r in rows_list if r["video_url"] in fake}
    print("pretend test clips:", sorted(fake))
    rows, X, Xm, key, el, y, truth = ar.load_neck_crops()
    te, tr = masks(rows, key, fake, arm_old - fake_fights)
    te &= np.array([rows[k]["fight_id"] in fake_fights for k in key])        # frozen fights are test here on purpose
    f, t, s = score_reader(ar, rows, X, Xm, key, el, y, truth, te, tr)
    print(f"arm: {len(t)} attempts scored, {len(np.unique(f))} fights, train frames {int(tr.sum())}")
    frows, fX, fXm, fkey, fel, _, fy, ftruth = cdt.load("flattened")
    fte = np.array([frows[k]["video_url"] in fake for k in fkey])
    ftr = np.array([frows[k]["fight_id"] in flat_old - fake_fights for k in fkey])
    att = {frows[k]["attacker"] for k in fkey[fte]}
    ftr &= np.array([frows[k]["attacker"] not in att for k in fkey])
    f2, t2, s2 = score_reader(ar, frows, fX, fXm, fkey, fel, fy, ftruth, fte, ftr)
    print(f"flattened: {len(t2)} attempts scored, train frames {int(ftr.sum())}")
    att_rows = [r for r in rows_list if r["video_url"] in fake and r["sub_type"] == "rnc"]
    st = detector_starts(rows_list, fake, att_rows)
    print(f"detector start: {len(st)} of {len(att_rows)} attempts found")
    (_, t3, _), m3, u3 = from_detector(ar, rows, truth, sorted(set(key[te])), st, fitted(ar, X, Xm, y, el, tr), "arm")
    (_, t4, _), m4, u4 = from_detector(ar, frows, ftruth, sorted(set(fkey[fte])), st,
                                       fitted(ar, fX, fXm, fy, fel, ftr), "flattened")
    print(f"from detector start: arm {len(t3)} read ({m3} missed, {u3} unreadable), "
          f"flattened {len(t4)} read ({m4} missed, {u4} unreadable)")
    print("plumbing OK (no scores printed: these are training fights)")


def real_run():
    import arm_reader as ar
    import clip_details_try as cdt
    tab = table()
    problems = [f"{c} not Labeled = yes" for c, ok in tab if not ok]
    if REPORT.exists():
        problems.append(f"{REPORT.name} exists: the test has already run once")
    if not LIGHT_FREEZE.exists():
        problems.append("choke-on light not frozen (no freeze note)")
    tests = {c for c, _ in tab}
    lights = light_clips() & tests
    if not lights:
        problems.append("no clip marked for the choke-on light")
    for c in tests:
        has_att = any(r["video_url"] == c and r["sub_type"] == "rnc" for r in label_rows())
        if not clip_on_disk(c):
            problems.append(f"video {c} not on disk")
        for need in ([CROPS / c / "feats.npz", PAIR / f"{c}.npz", FRAMES / f"{c}.npz"] if has_att else []) + \
                ([LIGHT_DIR / f"{c}.npz"] if c in lights else []):
            if not need.exists():
                problems.append(f"missing {need.relative_to(ROOT).as_posix()}")
    if any(d.is_dir() and (d / "index.csv").exists() and not (d / "feats.npz").exists() for d in CROPS.iterdir()):
        problems.append("some neck-crop folders have no feats.npz (arm_reader.load would compute CLIP here)")
    if READER_FP_CHECK not in ("a",):
        problems.append("owner decision 3 (reader false-positive check) not set; option b is not built yet")
    if problems:
        print("NOT RUN:\n  " + "\n  ".join(sorted(set(problems)))); sys.exit(1)
    fr = json.loads(LIGHT_FREEZE.read_text(encoding="utf-8"))
    rows_list = label_rows()
    test_fights = {r["fight_id"] for r in rows_list if r["video_url"] in tests}
    if set(fr["train_fights"]) & test_fights:
        print("NOT RUN: the light was trained on a test fight"); sys.exit(1)
    name = "Second new-fight test (#26)" if SET2 else "New-fight test (#22)"
    REPORT.write_text(f"# {name}: started, not finished\n", encoding="utf-8")   # lock first
    out = [f"# {name} of the three vision parts, scored once", "",
           f"Generated by `research/attempt_clf/newfight_test.py{' --set 2' if SET2 else ''}`. Bars fixed 2026-12-08 "
           "before any score was seen."
           + (" Test fights: `phase3_labels/NEW_TEST_FIGHTS_2.md` (12 fights first labeled 2026-12-09). The choke-on "
              "light is scored only on the 6 fights whose attackers were not in its training (owner, 2026-12-10)."
              if SET2 else ""), ""]
    arm_old, flat_old = frozen(ARM_FROZEN), frozen(FLAT_FROZEN)
    rows, X, Xm, key, el, y, truth = ar.load_neck_crops()
    te, tr = masks(rows, key, tests, arm_old)
    arm = judge(ar, *score_reader(ar, rows, X, Xm, key, el, y, truth, te, tr))
    te2 = te & np.array([rows[k]["video_url"] not in ALREADY_SEEN_ARM for k in key])
    arm_new = judge(ar, *score_reader(ar, rows, X, Xm, key, el, y, truth, te2, tr))
    frows, fX, fXm, fkey, fel, _, fy, ftruth = cdt.load("flattened")
    fte, ftr = masks(frows, fkey, tests, flat_old)
    flat = judge(ar, *score_reader(ar, frows, fX, fXm, fkey, fel, fy, ftruth, fte, ftr))
    gfrows, gX, gXm, gkey, gel, _, gy, gtruth = cdt.load("flattened_frame")
    gte, gtr = masks(gfrows, gkey, tests, flat_old)
    gf, gt, gs = score_reader(ar, gfrows, gX, gXm, gkey, gel, gy, gtruth, gte, gtr)
    frame = judge(ar, gf, gt, gs)
    tl = {}
    for c in lights:
        d = np.load(LIGHT_DIR / f"{c}.npz")
        tl[c] = (d["t"], d["score"], d["lit"])
    by = {}
    for r in rows_list:
        by.setdefault(r["video_url"], []).append(r)
    light = light_metrics(tl, by)
    att_rows = [r for r in rows_list if r["video_url"] in tests and r["sub_type"] == "rnc"]
    st = detector_starts(rows_list, tests, att_rows)
    a3, am, au = from_detector(ar, rows, truth, sorted(set(key[te])), st, fitted(ar, X, Xm, y, el, tr), "arm")
    f3, fm, fu = from_detector(ar, frows, ftruth, sorted(set(fkey[fte])), st, fitted(ar, fX, fXm, fy, fel, ftr), "flattened")
    arm_det, flat_det = judge(ar, *a3), judge(ar, *f3)
    arm_det["text"] += f" ({am} missed by the detector, {au} unreadable)"
    flat_det["text"] += f" ({fm} missed by the detector, {fu} unreadable)"
    cam = ("n/a" if "auc" not in frame or "auc" not in flat else
           "may read the camera shot" if frame["auc"] >= flat["auc"] - CAMERA_MARGIN else "crop beats whole frame")
    out += ["## Scores against the bars", "",
            f"- **Arm position reader, all test attempts:** {arm['text']}",
            *([f"- Arm position reader without the already-seen clip ({', '.join(ALREADY_SEEN_ARM)}): "
               f"{arm_new['text']}"] if ALREADY_SEEN_ARM else []),
            f"- **Flattened reader:** {flat['text']}",
            f"- **Choke-on light:** {light['attempts']} attempts, {light['caught']:.0%} caught (bar 50%), "
            f"{light['fp_per_min']:.2f} false positives/min over {light['nochoke_min']:.1f} min (bar 1.0), ROC-AUC "
            f"{light.get('auc', float('nan')):.2f} (95% {light.get('lo', float('nan')):.2f} to "
            f"{light.get('hi', float('nan')):.2f}) -> {'PASS' if light['pass'] else 'not passed'}",
            "  - Not comparable with Part 3 (1.1 false positives/min, 59% caught): here a run counts once it has 2 lit "
            "grid seconds (a 1-s span), Part 3 needed a 2-s span. The freeze was calibrated with this same counting, so "
            "freeze and test agree. Its on-cutoff was picked on training fights to keep false positives at or under "
            "1.0/min (the bar).", "",
            "## Checks", "",
            f"- Camera angle (flattened, whole frame): {frame['text']} -> {cam}",
            f"- Detector start: {len(st)} of {len(att_rows)} attempts found by the detector.",
            f"  - Arm position reader from detector start: {arm_det['text']}",
            f"  - Flattened reader from detector start: {flat_det['text']}",
            "- Reader false positives on ordinary footage: not applicable (owner, 2026-12-08); they only read an "
            "attempt that was already found.", ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def prep_features():
    """Every input the run needs, for the test clips only, by calling the extraction functions directly. Running
    attempt_clf.py or clip_details_try.py as scripts is NOT safe here: after extracting they print cross-validated
    scores that would then include the test attempts (and attempt_clf.py skips extraction when its cache exists).
    Prints counts only. The pose model and CLIP run on CPU: needs the owner's go (estimate in the dry-run report)."""
    sys.argv.append("--crop")                   # attempt_clf reads this at import: fighter-crop features (clips_crop)
    import attempt_clf as ac
    import factor_neck as fn
    tests = {c for c, _ in table()}
    real_path = ac.clip_path
    ac.clip_path = lambda name: real_path(name) if name in tests else ROOT / "data/clips/_not_a_test_clip_"
    sys.path.insert(0, str(ROOT / "tools"))
    import save_neck_crops as snc               # 1. neck crops (start - 2 s to end + 1 s), test clips only
    snc.main()
    for clip in sorted(tests):                  # 2. their CLIP features
        d = CROPS / clip
        if (d / "index.csv").exists() and not (d / "feats.npz").exists():
            fn.features(d); print(clip, "neck-crop features saved", flush=True)
    info = {k: v for k, v in ac.clips_and_windows().items() if k in tests}
    todo = {k: v for k, v in info.items() if not (PAIR / f"{k}.npz").exists()}
    if todo:                                    # 3. fighter-crop features over the watched stretch (detector, flattened)
        ac.extract_clip_features(todo, PAIR)
    import clip_details_try as cdt              # 4. whole-frame features around each attempt (camera check)
    cdt.extract_frames()
    print("prep done (no scores computed)")


MODES = {"--dry-run": dry_run, "--plumbing": plumbing, "--prep-features": prep_features, "--run-once": real_run}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("--set", "2")]
    if len(args) != 1 or args[0] not in MODES or ("--set" in sys.argv and not SET2):
        sys.exit("usage: newfight_test.py [--set 2] --dry-run | --plumbing | --prep-features | --run-once")
    MODES[args[0]]()
