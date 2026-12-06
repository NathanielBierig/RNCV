# Early display check: finish % from 2 s, and the HP rule (analysis only)

2026-12-06. Analysis only: no model, display rule, label or existing file was changed, and nothing is committed. Everything below is computed from `phase3_labels/labels.csv` (119 rows; 116 rnc attempts are scored, the 2 bell rows and the 1 non-rnc row are left out as in `state_model.load()`). The model is the current v0.8 (leave-one-fight-out, same fit as `calibrate_v08.py`), so each attempt is scored by a model that never saw its fight. The script is in the appendix. Terms: **Brier score** = average squared miss of the forecast (0 = perfect; guessing the average finish rate scores about 0.25 here); **model minus average** below zero = the model beats guessing the average.

**Sample caveat:** this is a finish-enriched sample (50 of 116 attempts finish, picked from finish lists), so absolute levels flatter the model and the finish rate is not the real-world rate. Compare rows with each other, not with the real world. The numbers also differ from `MODEL_SPEC.md` §4g/§4h, which scored an older 71-73 attempt label set.

## 1. Earliest real finish

| # | Seconds from attempt start to the finish | Attacker | Outcome | Label confidence (1-3) | Note in labels |
|---|---|---|---|---|---|
| 1 | **1.28** | Khamzat Chimaev | tap | 1 | defender had a jaw problem, tapped instantly to an over-the-jaw hold |
| 2 | 2.18 | Anthony Hernandez | tap | 2 | "super quick tap" |
| 3 | **2.65** | Renato Moicano | tap | 3 | after minutes of ground and pound, defender very tired |
| 4 | 2.98 | Shavkat Rakhmonov | tap | 3 | soon after the first attempt, defender tired |
| 5 | 4.01 | Dricus Du Plessis | tap | 2 | defender badly hurt |
| 6-10 | 4.70, 4.81, 4.84, 4.86, 4.92 | Oleinik, Smith, Nurmagomedov, Teixeira, Almeida | tap | 2-3 | |

- **The premise is almost right but not exact.** One finish ends at 1.28 s, i.e. *before* 2 s (a low-confidence label with an unusual cause). The earliest confidence-3 finish is **2.65 s**. So a finish at about 2 s does exist, but it is rare: **1 of 50 finishes by 2 s, 4 by 3 s, 4 by 4 s, 10 by 5 s.**
- Finish times overall: 5th percentile 2.8 s, 10th 4.6 s, 25th 6.3 s, median 9.5 s, 75th 12.9 s.
- The notes explain three of the four finishes before 3 s: an injured jaw (1.28 s) and tired defenders after ground and pound (2.65 s, 2.98 s). The 2.18 s tap has no explanation in the notes. I did not code defender freshness, so this is not a tested pattern.
- Timing is measured from the labeled attempt start (arm across the neck) to the tap/knockout frame; `attempt_end_s - attempt_start_s` agrees with the video times within about 0.1 s in the rows I checked. Two non-finish attempts also end before 2 s.

**What this does and doesn't mean for the number on screen.** The finish % is *the chance this attempt ends in a finish*, not the chance it finishes in this second. A 40% at 2 s is not a claim that a finish is due at 2 s, and "nobody finishes at 2 s" does not by itself make it wrong. What matters is whether the early numbers score worse than the later ones (section 2).

## 2. Brier score by time into the attempt

Each row: attempts still on at that moment, scored against how the attempt ended. Model = v0.8 at that second's position.

| Seconds into the attempt | Attempts still on | Of them, finish later | Brier, model | Brier, always the average | Model minus average | Mean shown % |
|---|---|---|---|---|---|---|
| 0 | 116 | 50 | 0.216 | 0.251 | -0.035 | 44% |
| 1 | 115 | 50 | 0.212 | 0.252 | -0.040 | 43% |
| **2** | 114 | 49 | 0.213 | 0.251 | -0.038 | 42% |
| 3 | 109 | 46 | 0.211 | 0.250 | -0.039 | 42% |
| 4 | 100 | 46 | 0.213 | 0.255 | -0.042 | 43% |
| 5 | 88 | 40 | 0.205 | 0.255 | -0.049 | 43% |
| 6 | 84 | 39 | 0.208 | 0.256 | -0.047 | 44% |
| 8 | 66 | 34 | 0.216 | 0.263 | -0.046 | 49% |
| 10 | 46 | 19 | 0.218 | 0.249 | -0.031 | 47% |
| 12 | 35 | 14 | 0.220 | 0.248 | -0.027 | 47% |
| 15 | 24 | 11 | 0.250 | 0.255 | -0.005 | 46% |
| 20 | 15 | 7 | 0.223 | 0.255 | -0.033 | 45% |
| 25 | 8 | 3 | 0.205 | 0.246 | -0.041 | 37% |

Averaged over each time window (every attempt counts once per window it reaches):

| Window of the attempt | Attempts with time in it | Brier, model | Brier, average | Model minus average |
|---|---|---|---|---|
| 0-2 s | 116 | 0.216 | 0.251 | -0.036 |
| 2-3 s | 114 | 0.212 | 0.251 | -0.039 |
| 3-4 s | 109 | 0.212 | 0.250 | -0.038 |
| 4-5 s | 100 | 0.209 | 0.255 | -0.046 |
| 5-7 s | 88 | 0.201 | 0.255 | -0.054 |
| 7-10 s | 75 | 0.200 | 0.256 | -0.056 |
| 10-15 s | 46 | 0.212 | 0.249 | -0.037 |
| 15-20 s | 24 | 0.234 | 0.255 | -0.021 |
| 20+ s | 15 | 0.202 | 0.255 | -0.053 |

**Reading (estimates, small groups):**
- 🟢 The early numbers are **not measurably worse** than later ones. 0-2 s scores 0.216, 2-5 s about 0.21, 5-10 s about 0.20. The gap between windows (about 0.01-0.02) is inside the noise for 40-116 attempts.
- 🟢 The model beats guessing the average at every time checked, by 0.04-0.05 at most times; it is weakest at 15+ s (-0.005 to -0.02; small n).
- 🟡 **Why nothing moves before 2 s:** the model uses the state coded at the 2-s landmark for the whole attempt up to 2 s, so the 0-2 s value is flat (median change 0.8 points between 0 s and 2 s). The real information is in the hand-coded 2-s state, which is looked at *after* 2 s of the attempt. Showing a number before 2 s therefore uses information from 2 s ("early-peeking" in a replay; in a live tool the 2-s state is not yet known). This, not accuracy, is the honest reason for starting at 2 s. This is my reading of the spec (`PREREG` landmark, `MODEL_SPEC.md` §8), not a measured effect.
- 🟡 From 2 s to 5 s the number can move a lot in single attempts (median 1.3 points, but the largest move is **61 points**) when a state change is coded, so the early numbers are not frozen once shown.

## 3. Alternatives (computed, not applied)

Scored as a mean over the time the viewer would see the number (each attempt counts once, over the part of it that is shown). "Same attempts, average" is the baseline on exactly those attempts, so rows with different attempt counts can be compared through the last two columns. 95% range = resampling whole fights (1000 resamples, seed 20261206).

| Display rule (what the viewer sees) | Attempts scored | Mean Brier over the time shown | Same attempts, always the average | Model minus average | 95% range of that difference |
|---|---|---|---|---|---|
| Now: shown from the start of the attempt (0 s) | 116 | 0.201 | 0.251 | -0.051 | -0.081 to -0.018 |
| Start at 1 s | 115 | 0.196 | 0.252 | -0.056 | -0.085 to -0.025 |
| **Start at 2 s (stated rule)** | 114 | 0.195 | 0.251 | -0.056 | -0.085 to -0.024 |
| Start at 3 s | 109 | 0.192 | 0.250 | -0.058 | -0.091 to -0.025 |
| Start at 4 s | 100 | 0.194 | 0.255 | -0.061 | -0.092 to -0.028 |
| Start at 5 s | 88 | 0.191 | 0.255 | -0.063 | -0.096 to -0.030 |
| From 0 s, early values pulled toward the average, full weight at 2 s | 116 | 0.204 | 0.251 | -0.048 | -0.072 to -0.024 |
| From 0 s, pulled toward the average, full weight at 4 s | 116 | 0.208 | 0.251 | -0.043 | -0.064 to -0.020 |
| From 2 s, pulled toward the average, full weight at 5 s | 114 | 0.200 | 0.251 | -0.051 | -0.077 to -0.025 |

**Marking early values "low confidence" (numbers unchanged, so the score is unchanged; this just splits it):**

| Flag until | Brier in the flagged part (model / average) | Brier after the flag (model / average) | Attempts that never leave the flag |
|---|---|---|---|
| 2 s | 0.216 / 0.251 | 0.195 / 0.251 | 2 |
| 3 s | 0.216 / 0.251 | 0.192 / 0.250 | 7 |
| 4 s | 0.215 / 0.251 | 0.194 / 0.255 | 16 |
| 5 s | 0.213 / 0.251 | 0.191 / 0.255 | 28 |

**What a later start costs (attempts the viewer would never see a number for):**

| Display starts at | Attempts that end before it | Finishes that end before it |
|---|---|---|
| 2 s | 2 of 116 | 1 of 50 |
| 3 s | 7 of 116 | 4 of 50 |
| 4 s | 16 of 116 | 4 of 50 |
| 5 s | 28 of 116 | 10 of 50 |

**Reading:**
- 🟢 Starting later improves the score only slightly (model-minus-average moves from -0.051 at 0 s to -0.056 at 2 s and -0.063 at 5 s), and **all those differences sit well inside the ranges**, which overlap almost completely. Part of the gain is just that short attempts drop out of the sample, not that the forecast got better. Nothing here is evidence that 2 s is a better or worse start than 3 s.
- 🟢 Pulling early values toward the average makes the score slightly *worse* (0.204-0.208 vs 0.201 from 0 s): the early numbers carry real information, so dampening them throws some away.
- 🟡 A low-confidence flag leaves the numbers (and Brier) untouched. The data don't show that the early part is less accurate, so the flag would be a caution about *leaked 2-s state and small samples*, not about measured error. A start at 5 s would hide 10 of 50 finishes (20%); a start at 3 s hides 4.
- 🟡 If the rule is kept at 2 s, the data say it costs 1 finish (the 1.28 s tap, confidence 1) and 2 attempts total. That is the cheapest option that avoids showing a pre-2-s number built on the 2-s label.

## 4. The HP rule against the data (floor 5, jump on finish)

HP is the CONSCIOUSNESS meter with the current v0.6 constants (9 s to empty, 2-s ramp-in, carry-over between attempts in a round), as in `hp_check.py` and `tools/app/rncv_model.js`. Floor rule as written in `docs/internal/SPEC_review_fixes.md` §D: stays at 5 until a finish.

**Is the rule in the code yet?** No. I found no floor in `tools/app/rncv_model.js`, `tools/app/index.html`, `tools/mvp/demo.py` or `tools/mvp/hud.py`; it is a planned fix (SPEC_review_fixes D), so the check below is of the rule on the data, not of the shipped display. Also, the code has HP **snap to 0** at a finish and finish chance snap to **100**; I found no "HP jumps to 100". I read your wording as the finish chance jumping to 100 and the HP going to 0. Tell me if you meant something else.

| Check | Result |
|---|---|
| Finishes where raw HP falls below 5 before the end | **12 of 50** (24%). So the floor changes what is shown in about a quarter of finishes |
| Failures (escape / let go) where raw HP falls below 5 | **7 of 66** (11%); these read "5, nearly out" and the fighter was not finished |
| Of the 19 attempts at the floor | 12 finished, 7 did not: 63% finished, vs 43% overall |
| Time spent at the floor before the finish (the 12 finishes) | 0.1-43 s; 5 of them more than 7 s (up to 43 s). A floor of 5 would show a flat, nearly empty bar for most of a long attempt |
| HP right before the finish snap (raw) | median **42**, middle half 15-70; above 20 in 35 of 50, above 50 in 23 of 50. The snap to 0 is usually a big jump, not a continuation |
| HP at the end of failures | median 81, middle half 33-95 |
| Finish chance right before the finish snap (leave-one-fight-out) | median **64%** (middle half 40-75%), so the snap to 100 is a median jump of 36 points; failures end at a median 29% |
| HP at the earliest finishes (end frame) | 1.2 s: 97 · 2.1 s: 89 · 2.6 s: 84 · 2.9 s: 77 · 4.0 s: 99 · 4.7 s: 74 · 4.8 s: 65, 68, 70 · 4.9 s: 51. **HP is at 51 or higher at every finish in the first 5 s, and at 65+ in 9 of 10** |

**Reading:**
- 🟢 The floor does what it was written to do: HP never reads 0 for a fighter who is still going, and the 7 failures that touch it would otherwise show "out" for a fighter who recovered (e.g. Oliveira twice, Figueiredo twice).
- 🟡 The snap is honest as an event marker (the result is shown after it happens, as in the spec), but HP is **not** a predictor of it: most finishes (38 of 50) never reach the floor and half snap from 42 or higher. Quick taps (the early finishes above) happen with HP near full.
- 🟡 The floor does not separate finishes from failures much: 63% finish when HP is at the floor, vs 43% overall (19 attempts; the 95% range would be wide). Matches `hp_check.md` (AUC 0.62).
- 🟡 The finish chance before the snap is only 64% in finishes, so the jump to 100 is a large one. It's an event marker, not a forecast failure, but the disclosure that "HP and finish % can run out before the fighter does" is supported.

## 5. Not done / limits

- 🟡 Estimates from 116 attempts and 50 finishes; most early-time groups are small (n=8-24 after 15 s). No difference above is shown to be real except "the model beats the average".
- 🟡 Brier by time conditions on attempts still going, so later windows drop the short attempts and the model cannot adjust for the fact that no finish has happened yet (it has no time term, by design).
- ⚪ Not tested: a time-dependent adjustment, a live (not landmark-state) version of the early value, calibration slope by time (the spec's slope of 0.55 applies overall; I did not split it by time).
- ⚪ Did not reproduce the exact §4g/§4h table on the old 71-73 attempt set. The present label file has more attempts, so the figures differ.

## 6. Added later: Brier in the last 3 s before the end

Same fit and sample as sections 2-3 (116 attempts, v0.8, leave-one-fight-out). "End" = the labeled end frame: the tap or knockout for finishes, the escape or position-change frame for the rest. Each attempt is scored over its last 3 s (every attempt counts once). Seconds are measured back from the end. Same fight-resampling ranges as before.

| Group | Window before the end | Attempts | Mean shown % | Brier, model | Brier, average | Model minus average | 95% range |
|---|---|---|---|---|---|---|---|
| All attempts | **last 3 s** | 116 | 45% | **0.182** | 0.251 | -0.070 | -0.103 to -0.034 |
| All attempts | 3 to 2 s before | 114 | 44% | 0.180 | 0.251 | -0.071 | -0.103 to -0.036 |
| All attempts | 2 to 1 s before | 115 | 44% | 0.178 | 0.252 | -0.074 | -0.105 to -0.038 |
| All attempts | last 1 s | 116 | 45% | 0.180 | 0.251 | -0.071 | -0.105 to -0.037 |
| All attempts | 6 to 3 s before (comparison) | 109 | 43% | 0.193 | 0.250 | -0.057 | -0.090 to -0.021 |
| Finishes | **last 3 s** | 50 | 59% | **0.215** | 0.325 | -0.110 | -0.165 to -0.049 |
| Finishes | last 1 s | 50 | 59% | 0.210 | 0.325 | -0.115 | -0.166 to -0.056 |
| Finishes | 6 to 3 s before (comparison) | 46 | 55% | 0.249 | 0.325 | -0.076 | -0.137 to -0.016 |
| Did not finish | **last 3 s** | 66 | 34% | **0.156** | 0.195 | -0.039 | -0.076 to +0.003 |
| Did not finish | last 1 s | 66 | 34% | 0.158 | 0.195 | -0.037 | -0.074 to +0.012 |
| Did not finish | 6 to 3 s before (comparison) | 63 | 34% | 0.153 | 0.195 | -0.043 | -0.081 to +0.005 |

**Reading:**
- 🟢 The last 3 s score **0.182**, better than the whole-attempt figure (0.201) and the first 5 s (about 0.21). The model beats the average here by 0.070 (range -0.103 to -0.034).
- 🟡 **Most of the gain is in finishes** (0.215 vs 0.325 for the average; 0.249 in the 6-3 s before). Late state changes (a locked grip, a hidden hand) are coded close to the end and the model sees them. For attempts that ended without a finish the gain is small and its range touches 0.
- 🟡 **Not a clean forecast.** Choosing the last 3 s means choosing the window by how the attempt ended, and labels near the end are coded knowing how it ended. Treat this as "does the number agree with the ending", not as accuracy of a prediction made 3 s ahead.
- 🟡 Inside the last 3 s the number hardly moves (median change 0 points, largest 34). At the last frame it reads a median 68% for finishes and 28% for the rest; calling a finish at 50% is right for 68% of finishes and 76% of non-finishes. So the model is only moderately sharp, even right at the end.
- Note: a commit made during this session (`e63e44e`, drops attacker fatigue from v0.8, Brier tie) touched `run_v07_coach.py`. My runs started before I saw it; its own note says the score is the same (0.216 at 2 s), so no figure here should move more than a hair, but I did not rerun after it.

## Appendix: script

Run from a venv with numpy (`%USERPROFILE%\.venvs\rncv`), with `research/model` on `sys.path`. Saved here instead of in the repo because the instruction was to add one file only.

<details><summary>early_display.py (prints the tables above)</summary>

```python
"""Analysis only: early-display check for the finish chance and HP. Changes nothing in the repo; prints markdown."""
import csv, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repo root (adjust to where the script lives)
sys.path.insert(0, str(ROOT / "research/model"))
import model_v07 as m
import run_v07_coach as rc
import state_model as sm

SUCCESS = sm.SUCCESS
STEP = 0.25
rc.setup(lean=True)                      # v0.8 = current model
rows = sm.load()
m.D0.update(m.round_d0(rows))
sm.SQUEEZE, sm.CONSCIOUSNESS = sm.SQUEEZE_V06, sm.CONSCIOUSNESS_V06
sm.USE_FATIGUE = False
cards = list(csv.DictReader(open(ROOT / "research/model/priors_v07.csv", encoding="utf-8")))
out = []
P = out.append

# ---------- A. earliest finishes (all labels, not only the model sample) ----------
allrows = list(csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")))
fins = sorted(((float(r["video_time_end"]) - float(r["video_time_start"]), r) for r in allrows if r["outcome"] in SUCCESS),
              key=lambda z: z[0])
durs = np.array([d for d, _ in fins])
P(f"Labels: {len(allrows)} rows, {len(fins)} finishes (tap {sum(r['outcome']=='tap' for _, r in fins)}, "
  f"ref stop {sum(r['outcome']=='ref_stop' for _, r in fins)}, unconscious {sum(r['outcome']=='unconscious' for _, r in fins)}).")
A = ["| # | Seconds from attempt start to the finish | Fighter (attacker) | Outcome | Label confidence (1-3) | Note |", "|---|---|---|---|---|---|"]
for i, (d, r) in enumerate(fins[:10], 1):
    A.append(f"| {i} | {d:.2f} | {r['attacker']} | {r['outcome']} | {r['confidence']} | {r['notes'].split(';')[0][:70]} |")
P("\n".join(A))
qs = np.percentile(durs, [0, 5, 10, 25, 50, 75])
P(f"Finish times: min {qs[0]:.2f}, 5th pct {qs[1]:.1f}, 10th {qs[2]:.1f}, 25th {qs[3]:.1f}, median {qs[4]:.1f}, 75th {qs[5]:.1f} s.")
P(f"Finishes by 2 s: {(durs<=2).sum()}; by 3 s: {(durs<=3).sum()}; by 4 s: {(durs<=4).sum()}; by 5 s: {(durs<=5).sum()}; of {len(durs)}.")
fin_conf3 = [(d, r) for d, r in fins if r["confidence"] == "3"]
P(f"Earliest finish at confidence 3: {fin_conf3[0][0]:.2f} s ({fin_conf3[0][1]['attacker']}).")
nonfin = sorted(float(r["video_time_end"]) - float(r["video_time_start"]) for r in allrows if r["outcome"] not in SUCCESS)
P(f"Non-finish attempts: {len(nonfin)}; shortest {nonfin[0]:.2f} s; ended before 2 s: {sum(x<2 for x in nonfin)}; before 3 s: {sum(x<3 for x in nonfin)}.")
A_text = out[:]; out.clear()

# ---------- B. LOFO v0.8 curves ----------
fids = sorted({r["fight_id"] for r in rows})
curves = []          # (y, dur, times, p(t), base, row)
for fid in fids:
    tr = [r for r in rows if r["fight_id"] != fid]
    beta = rc.fit_cov(tr, cards)[0]
    base = (sum(q["outcome"] in SUCCESS for q in tr) + 1) / (len(tr) + 2)
    for r in rows:
        if r["fight_id"] != fid:
            continue
        dur = sm.duration(r)
        ts = np.arange(0, dur, STEP)
        ps = np.array([sm.predict(beta, m.x_at(r, t)) for t in ts])
        curves.append((float(r["outcome"] in SUCCESS), dur, ts, ps, base, r))
Y = np.array([c[0] for c in curves]); N = len(curves)
P(f"Model sample: {N} attempts, {len(fids)} fights, {int(Y.sum())} finishes. Model = v0.8, leave-one-fight-out, same as calibrate_v08.py.")

def snap(t):
    """Attempts still on at t: Brier of the model and of the average."""
    sel = [c for c in curves if c[1] > t]
    if not sel:
        return None
    y = np.array([c[0] for c in sel]); p = np.array([c[3][min(len(c[3]) - 1, int(round(t / STEP)))] for c in sel])
    b = np.array([c[4] for c in sel])
    return len(sel), int(y.sum()), np.mean((p - y) ** 2), np.mean((b - y) ** 2), p.mean()

B = ["| Seconds into the attempt | Attempts still on | Of them, finish later | Brier, model | Brier, always the average | Model minus average (negative = model better) | Mean shown % |", "|---|---|---|---|---|---|---|"]
snaps = {}
for t in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25):
    s = snap(t)
    if s:
        snaps[t] = s
        B.append(f"| {t} | {s[0]} | {s[1]} | {s[2]:.3f} | {s[3]:.3f} | {s[2]-s[3]:+.3f} | {100*s[4]:.0f}% |")
B_snap = "\n".join(B)

def window(c, lo, hi, kind="model", shrink=None):
    """Mean squared error over [lo, hi) within one attempt (None if the attempt has no time there)."""
    y, dur, ts, ps, base, r = c
    k = (ts >= lo) & (ts < hi)
    if not k.any():
        return None
    p = ps[k]
    if kind == "base":
        p = np.full(k.sum(), base)
    elif kind == "shrunk":                      # blend toward the average until `shrink` seconds
        w = np.minimum(1.0, ts[k] / shrink)
        p = base + (ps[k] - base) * w
    return float(np.mean((p - y) ** 2))

def avg_over(lo, hi, kind="model", shrink=None, subset=None):
    v = [window(c, lo, hi, kind, shrink) for c in curves if (subset is None or subset(c))]
    v = [x for x in v if x is not None]
    return len(v), float(np.mean(v)) if v else float("nan")

Bw = ["| Window of the attempt | Attempts with time in it | Brier, model | Brier, average | Model minus average |", "|---|---|---|---|---|"]
for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 10), (10, 15), (15, 20), (20, 99)):
    n, bm = avg_over(lo, hi); _, bb = avg_over(lo, hi, "base")
    if n:
        Bw.append(f"| {lo}-{hi if hi<99 else '+'} s | {n} | {bm:.3f} | {bb:.3f} | {bm-bb:+.3f} |")
B_win = "\n".join(Bw)

# bootstrap over fights for the early-vs-late difference in skill
fid_arr = np.array([c[5]["fight_id"] for c in curves])
rng = np.random.default_rng(20261206)
def boot(fn, B=2000):
    vals = []
    ufid = np.unique(fid_arr)
    for _ in range(B):
        pick = rng.choice(ufid, len(ufid))
        idx = np.concatenate([np.where(fid_arr == f)[0] for f in pick])
        vals.append(fn(idx))
    return np.percentile(vals, [2.5, 97.5])

def skill_window(idx, lo, hi):
    a = [window(curves[i], lo, hi) for i in idx]; b = [window(curves[i], lo, hi, "base") for i in idx]
    a = [x for x in a if x is not None]; b = [x for x in b if x is not None]
    return np.mean(a) - np.mean(b)

# ---------- C. alternatives ----------
alts = ["| Display rule (what the viewer sees) | Attempts scored | Mean Brier over the time shown | Same attempts, always the average | Model minus average | 95% range of that difference (resampling fights) |", "|---|---|---|---|---|---|"]
def alt_row(label, lo, kind="model", shrink=None, flag_only_after=None):
    n, bm = avg_over(lo, 999, kind, shrink)
    sub = lambda c: c[1] > lo
    _, bb = avg_over(lo, 999, "base")
    def fn(idx):
        a = [window(curves[i], lo, 999, kind, shrink) for i in idx]; b = [window(curves[i], lo, 999, "base") for i in idx]
        a = [x for x in a if x is not None]; b = [x for x in b if x is not None]
        return np.mean(a) - np.mean(b)
    ci = boot(fn, 1000)
    alts.append(f"| {label} | {n} | {bm:.3f} | {bb:.3f} | {bm-bb:+.3f} | {ci[0]:+.3f} to {ci[1]:+.3f} |")
    return n, bm, bb
alt_row("Now: shown from the start of the attempt (0 s)", 0.0)
alt_row("Start at 1 s", 1.0)
alt_row("Start at 2 s (the stated rule)", 2.0)
alt_row("Start at 3 s", 3.0)
alt_row("Start at 4 s", 4.0)
alt_row("Start at 5 s", 5.0)
alt_row("Shown from 0 s, early values shrunk toward the average (full weight at 2 s)", 0.0, "shrunk", 2.0)
alt_row("Shown from 0 s, early values shrunk toward the average (full weight at 4 s)", 0.0, "shrunk", 4.0)
alt_row("Shown from 2 s, shrunk toward the average (full weight at 5 s)", 2.0, "shrunk", 5.0)
C_alt = "\n".join(alts)

# low-confidence flag: the numbers do not change, so score the flagged and the unflagged part separately
lc = ["| Low-confidence flag until | Brier in the flagged part (model / average) | Brier after the flag (model / average) | Attempts that never leave the flag |", "|---|---|---|---|"]
for T in (2, 3, 4, 5):
    n1, a1 = avg_over(0, T); _, b1 = avg_over(0, T, "base")
    n2, a2 = avg_over(T, 999); _, b2 = avg_over(T, 999, "base")
    lc.append(f"| {T} s | {a1:.3f} / {b1:.3f} (n={n1}) | {a2:.3f} / {b2:.3f} (n={n2}) | {N-n2} |")
C_lc = "\n".join(lc)

# how early values behave: do they move? (the 2-s anchor)
def shown_change(c, a, b):
    y, dur, ts, ps, base, r = c
    if dur <= b: return None
    return ps[int(round(b / STEP))] - ps[int(round(a / STEP))]
mv = [shown_change(c, 0, 2) for c in curves]; mv = [x for x in mv if x is not None]
mv2 = [shown_change(c, 2, 5) for c in curves]; mv2 = [x for x in mv2 if x is not None]
move = f"Median absolute change in the shown value, 0 s to 2 s: {100*np.median(np.abs(mv)):.1f} points (max {100*np.max(np.abs(mv)):.0f}); 2 s to 5 s: {100*np.median(np.abs(mv2)):.1f} points (max {100*np.max(np.abs(mv2)):.0f})."

# attempts that end (finish or not) before T: what is lost if display starts at T
lost = []
for T in (2, 3, 4, 5):
    fin_lost = sum(1 for c in curves if c[0] == 1 and c[1] <= T); all_lost = sum(1 for c in curves if c[1] <= T)
    lost.append(f"| {T} s | {all_lost} of {N} | {fin_lost} of {int(Y.sum())} |")
lost_t = "| Display starts at | Attempts that end before it (never shown) | Finishes that end before it (never shown) |\n|---|---|---|\n" + "\n".join(lost)

# ---------- D. HP rule ----------
FLOOR = 5.0
def hp_traces(rows, g, ramp):
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows: by[(r["fight_id"], r["round"])].append(r)
    res = []
    for rs in by.values():
        Bq = Dq = 0.0; prev_end = None
        for r in sorted(rs, key=lambda q: float(q["video_time_start"])):
            if prev_end is not None:
                gap = max(0.0, float(r["video_time_start"]) - prev_end)
                Bq *= math.exp(-gap / g["blood_recovery_secs"]); Dq *= math.exp(-gap / g["fatigue_recovery_secs"])
            tr = sm.consciousness_trace(r, g=g, start=(Bq, Dq), ramp_in=ramp)
            Bq, Dq = tr[-1][2], tr[-1][3]; prev_end = float(r["video_time_end"])
            res.append((r, tr))
    return res
g = sm.CONSCIOUSNESS
tr_all = hp_traces(rows, g, sm.LANDMARK)
hp_rows = []
fin_before = []; fail_end = []
reach_fin = reach_fail = 0; nfin = nfail = 0; below_floor_fin = []; fl_before_end = 0
fin_lastp = []; first0 = []
for r, tr in tr_all:
    final = tr[-1][1]; mn = min(p[1] for p in tr)
    hit = next((p[0] for p in tr if p[1] < FLOOR), None)
    fin = r["outcome"] in SUCCESS
    if fin:
        nfin += 1; reach_fin += hit is not None; fin_before.append(final)
        if hit is not None: first0.append(tr[-1][0] - hit)
    else:
        nfail += 1; reach_fail += hit is not None; fail_end.append(final)
# jump sizes
jump_fin = np.array(fin_before)           # raw HP just before the snap to 0 (displayed with floor 5)
disp = np.maximum(jump_fin, FLOOR)
# finish chance: shown just before the end vs 100 (model value, not LOFO-fitted: use LOFO curves)
fc_before = [c[3][-1] for c in curves if c[0] == 1]
fc_before_fail = [c[3][-1] for c in curves if c[0] == 0]
# HP floor effect on attempts: how much time spent at floor
time_at_floor = []
for r, tr in tr_all:
    k = sum(1 for p in tr if p[1] < FLOOR) * 0.1
    time_at_floor.append((k, r["outcome"] in SUCCESS, tr[-1][0]))
# HP early values: what does HP read at 2 s?
hp2 = [next(p[1] for p in tr if p[0] >= 2.0) for r, tr in tr_all if tr[-1][0] >= 2.0]
hp_early_fin_min = []
for r, tr in tr_all:
    if r["outcome"] in SUCCESS and tr[-1][0] < 5:
        hp_early_fin_min.append((round(tr[-1][0], 2), round(tr[-1][1])))
# did HP fall at all in 0-2s ramp and what does it read at the earliest finishes?
hp_t = lambda r, tr, t: next((p[1] for p in tr if p[0] >= t), tr[-1][1])
rowsD = []
for T in (2, 5, 10):
    fin_ts = [(tr[-1][1]) for r, tr in tr_all if r["outcome"] in SUCCESS and tr[-1][0] <= T]
    rowsD.append((T, len(fin_ts), [round(x) for x in fin_ts]))
# false floors: failures that reach floor, and whether they are survivors that escaped at what time
fl_fail = [(r["attacker"], round(tr[-1][0], 1), r["outcome"]) for r, tr in tr_all if r["outcome"] not in SUCCESS and any(p[1] < FLOOR for p in tr)]
fl_fin = [(r["attacker"], round(tr[-1][0], 1), round(tr[-1][0] - next(p[0] for p in tr if p[1] < FLOOR), 1)) for r, tr in tr_all if r["outcome"] in SUCCESS and any(p[1] < FLOOR for p in tr)]
fl_fin_unfloored_lt = int(sum(1 for x in jump_fin if x > 20))

# per-time: in finishes, HP raw at 50/75/100% of the way
def hp_pct_of_way(f):
    v = []
    for r, tr in tr_all:
        if r["outcome"] in SUCCESS:
            i = min(len(tr) - 1, int(f * (len(tr) - 1))); v.append(tr[i][1])
    return np.median(v)

print("# RAW")
print("\n".join(A_text))
print("\nB_snap\n" + B_snap); print("\nB_win\n" + B_win); print("\nALT\n" + C_alt); print("\nLC\n" + C_lc); print("\n" + move); print("\n" + lost_t)
print("\nHP: finishes", nfin, "reach<5:", reach_fin, "failures", nfail, "reach<5:", reach_fail)
print("HP just before the snap (raw), finishes: median %.0f, IQR %s, share >20: %d/%d, share >50: %d/%d" %
      (np.median(jump_fin), np.percentile(jump_fin, [25, 75]).round(0), (jump_fin > 20).sum(), nfin, (jump_fin > 50).sum(), nfin))
print("HP at end, failures: median %.0f, IQR %s, <5: %d" % (np.median(fail_end), np.percentile(fail_end, [25, 75]).round(0), sum(x < 5 for x in fail_end)))
print("floor failures:", fl_fail); print("floor finishes (attacker, end s, seconds at floor before end):", fl_fin)
print("HP at 2 s: median %.0f min %.0f" % (np.median(hp2), min(hp2)))
print("early finishes (end s, HP at end):", sorted(hp_early_fin_min))
print("LOFO finish chance just before end: finishes median %.2f (IQR %s) ; failures median %.2f" % (np.median(fc_before), np.percentile(fc_before, [25, 75]).round(2), np.median(fc_before_fail)))
print("jump of finish chance at the snap (100 - last value): median %.0f points" % (100 * (1 - np.median(fc_before))))
print("time at floor before finish: ", sorted(round(x[0], 1) for x in time_at_floor if x[1] and x[0] > 0))
print("HP median at 50/75/100% of way, finishes:", [round(hp_pct_of_way(f)) for f in (0.5, 0.75, 1.0)])
import json
json.dump({"snaps": {str(k): [float(x) for x in v] for k, v in snaps.items()}}, open(Path(sys.argv[1]) / "snaps.json", "w")) if len(sys.argv) > 1 else None
```

</details>
