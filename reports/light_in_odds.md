# Does the choke-on light help the finish odds? (#22 step 2)

2026-12-08, overnight. Code: [`research/model/light_in_odds.py`](../research/model/light_in_odds.py). Nothing committed; no model file or default changed.

🟢 done · 🟡 in progress · 🔴 needs the owner · ⚪ not started

## Rules fixed before running

Written into the script's docstring before any result was computed.

- **Light value per attempt:** the light's smoothed score (its trailing 3-s average) at the finish model's 2-s mark. It's the continuous score, not the on/off light, because the on/off cutoffs were set on all the out-of-fold scores.
  - 41 frozen training fights: **out-of-fold** values, so the light never saw the fight it scores (leave-one-fight-out, the freeze recipe).
  - Fights left out of the freeze: the frozen model on their saved crops (it never trained on them). The freeze's left-out list is the 3 test fights plus 2 fights by the same attackers. Only one of those 2 has saved crops (Rakhmonov vs Prazeres); the test fights use their timelines (next line).
  - New test fights: their saved frozen timelines (never trained on).
  - No new model pass: saved CLIP features and timelines only.
- **Finish model:** v0.8b exactly as published (top box of `docs/MODEL_SPEC.md`), plus one extra input, the light value.
  - The value is standardized with the training attempts' mean and spread inside each leave-one-fight-out fold.
  - Attempts with no light value, and the scenario cards, get the neutral value (the training mean).
  - Prior on the light's weight: no effect on average, spread 1.5 on the log-odds scale. That's the same as the other hand details that have no coach number.
- **Same attempts for every model:** all models train on every usable attempt, the published v0.8b training set. They are all scored on the same subset: the attempts that have a light value.
- **Models:**
  - always the average;
  - source-only baseline (finish-list round or not);
  - no detail (v0.8b with every hand detail locked at no effect);
  - light only;
  - hand labels (v0.8b);
  - hand labels + light.
- **Score that decides:** Brier at 2 s, leave-one-fight-out, with 95% ranges from resampling whole fights 4,000 times (the same method as `reports/rerun_v07c_v08.md`).
- **Rule:** the light may join the odds only if (hand + light) minus (hand) is **≤ 0** (it doesn't make them worse).
- **Shown, never deciding:**
  - light only vs no detail (does the light carry any finish information by itself?);
  - every model vs the source-only baseline;
  - Brier over every second, log loss, ranking (AUC).

## Bottom line

- 🟢 **The light does not join the odds.** Adding it to v0.8b makes the 2-s Brier slightly **worse**: +0.005 (95% range +0.002 to +0.009). It's small, but the whole range sits on the worse side, so it fails the rule fixed above.
- 🟢 **The light carries no finish information by itself.** Light only vs no detail: +0.004 (−0.001 to +0.009), a tie that leans worse.
  - At the 2-s mark the light's score is no higher for attempts that finished (mean −0.25, 35 finishes) than for ones that didn't (−0.08, 59).
  - Its fitted weight is about x1.0 per standard deviation (x1.04 next to the hand labels, x0.90 alone).
- This is expected. The light was built to say *whether* a choke is on, not *how good* it is. Inside an attempt it is on for finishes and escapes alike.
- 🔴 **Unchanged, and the bigger issue:** on these 94 attempts, the hand-label model (0.213) still does not beat the source-only baseline (0.160). That's the same finding as `reports/rerun_v07c_v08.md`.
- **Owner's call (not urgent):** keep the light out of the odds and show it only as a "choke on?" indicator in the demo (#22 step 3)? Recommended.

## Data

- **Usable attempts:** 124 from 64 fights (today's `labels.csv`): 8 more than the published 116, including the 6 new test attempts.
- **With a light value:** 94 attempts from 45 fights (35 finishes):
  - 86 out-of-fold;
  - 2 from the frozen model on Rakhmonov vs Prazeres (a same-attacker fight left out of the freeze);
  - 6 from the new test fights' frozen timelines.
- **No light value:** 30 attempts, mostly from videos with no saved neck crops (not checked one by one).
- **Check:** rebuilding the light's out-of-fold scores reproduced the freeze: ROC-AUC 0.8295 vs 0.8296, on-cutoff 1.088 vs 1.085, 0.82 false alarms/min, 72% caught. The tiny cutoff gap is solver noise.

## Results (leave-one-fight-out, the same 94 attempts for every model)

| Model | Brier at 2 s | Brier, every second | Log loss | AUC |
|---|---|---|---|---|
| Always the average | 0.243 | 0.243 | 0.679 | 0.08 |
| Source-only baseline | **0.160** | **0.160** | **0.492** | 0.67 |
| No detail (hand details locked) | 0.243 | 0.243 | 0.679 | 0.09 |
| Light only | 0.247 | 0.247 | 0.687 | 0.30 |
| Hand labels (v0.8b) | 0.213 | 0.195 | 0.619 | 0.68 |
| Hand labels + light | 0.218 | 0.199 | 0.631 | 0.67 |

Lower is better for Brier and log loss. The tiny AUC of "always the average" is a known quirk of leave-one-fight-out averages: leaving out a fight with finishes lowers its own forecast. It means nothing.

**Differences at 2 s (a minus b; negative = a is better), 95% range by fight:**

| Comparison | At 2 s | Every second |
|---|---|---|
| **hand + light − hand (the rule)** | **+0.0046 (+0.0015 to +0.0091)** | +0.0044 (+0.0015 to +0.0089) |
| light only − no detail | +0.0040 (−0.0008 to +0.0092) | +0.0040 (−0.0008 to +0.0092) |
| hand − no detail | −0.0298 (−0.0669 to +0.0134) | −0.0479 (−0.0821 to −0.0106) |
| hand − source-only | +0.0527 (−0.0101 to +0.1129) | +0.0346 (−0.0262 to +0.0892) |
| hand + light − source-only | +0.0573 (−0.0068 to +0.1182) | +0.0391 (−0.0233 to +0.0946) |
| light only − source-only | +0.0865 (+0.0395 to +0.1287) | +0.0865 (+0.0395 to +0.1287) |

"No detail" equals "always the average" here, because no attempt in the file is from a random fight, so the source flag in v0.8b never varies.

## Caveats

- 94 attempts and 45 fights is small, so differences of a few thousandths are close to noise. Still, the rule only asks "not worse", and the light failed that with its whole range on the worse side.
- The light values for fights in the finish model's training folds came from light models that saw the held-out fight's frames. That's a second-order leak, and it could only flatter the light, which still lost.
- Only one way of using the light was tried (its score at 2 s), as fixed in advance. Other uses (how long it has been on, its peak) were not tried. Trying several after seeing this result would be tuning on the scored attempts.
