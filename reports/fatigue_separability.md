# Can the labels separate attacker fatigue from defender HP drain?

2026-12-06. Read-only check; the model (v0.8, [MODEL_SPEC.md](../docs/MODEL_SPEC.md)) is unchanged. Not committed. Script: [fatigue_separability.py](../research/model/fatigue_separability.py), output: [fatigue_separability_output.txt](../research/model/fatigue_separability_output.txt).

🟢 done · 🔴 problem

## Short answer

- 🔴 **No. The labels cannot separate the two effects.** Nothing in `labels.csv` measures fatigue, so there are 0 attempts with fatigue labeled. Both effects are formulas of the same thing, squeeze-seconds so far, and they move almost together.
- 🟢 What the data does show is the **net** effect, and in the model's own units it is **flat**: the chance that an attempt still running at time t ends in a finish stays at about 41–52% from 0 s to 20+ s. (The per-second hazard does rise, see §2, but that is a different quantity.) Flat fits HP drain and fatigue cancelling, or both being near zero. It cannot tell these apart.

## 1. How many attempts have fatigue labeled?

**Zero.** No column is about fatigue, tiredness or fading (checked all 35 columns, and `LABEL_SCHEMA.md`). In the model, attacker fatigue is `1 − exp(−G/12 s)`, where G = seconds held, weighted by a hand-set squeeze strength per position (`state_model.py`). So it is computed from the labeled position and the attempt's length. It is not observed.

What exists that is *near* fatigue (116 attempts used by the model; 3 of 119 rows are dropped: 2 bell, 1 other choke):

| Field | Attempts | Use |
|---|---|---|
| `state_changes` (position changes after the 2-s mark) | 58 | The only thing that makes fatigue differ from plain time: a longer *weak* squeeze tires less than a shorter strong one. |
| Several attempts in one round (re-attack) | 85 attempts, 29 rounds | Carries defender fatigue between attempts. Tested in v0.8 work, rejected (no gain). Not attacker fatigue. |
| `defender_hurt_before` | 44 (9 hurt, 1 knockdown) | Defender's state going in, not the attacker's. |
| `fight_time_s` / round | 114 | Fight-level tiredness proxy. Not tested here. |
| Attempts that last long | ≥10 s: 44, ≥15 s: 24, ≥20 s: 15 | Where fatigue would show. 11 of the 24 long ones finished. |

## 2. Finish rate by time into the attempt

Discrete-time hazard: of the attempts still on at the start of a time bin, how many finish in it (escapes and position changes end an attempt without a finish). 116 attempts, 50 finishes.

Two different questions. **Hazard** = of those still on at the start of the bin, how many finish *in that bin*. **Eventual** = of those still on at that moment, how many *ever* finish. The model's finish % F(t) is the second one, and it is what the fatigue term shrinks.

| Time into attempt | Still on | Finished in bin | Ended otherwise | Hazard in bin | **Eventual finish, all** | **Eventual finish, arm under chin + locked** |
|---|---|---|---|---|---|---|
| 0–2 s | 116 | 1 | 1 | 1% | 50/116 = 43% | 23/45 = 51% |
| 2–4 s | 114 | 3 | 11 | 3% | 49/114 = 43% | 23/44 = 52% |
| 4–6 s | 100 | 7 | 9 | 7% | 46/100 = 46% | 24/47 = 51% |
| 6–8 s | 84 | 5 | 13 | 6% | 39/84 = 46% | 21/45 = 47% |
| 8–10 s | 66 | 15 | 5 | 23% | 34/66 = 52% | 22/42 = 52% |
| 10–15 s | 46 | 8 | 14 | 17% | 19/46 = 41% | 14/31 = 45% |
| 15–20 s | 24 | 4 | 5 | 17% | 11/24 = 46% | 8/17 = 47% |
| 20+ s | 15 | 7 | 8 | 47% | 7/15 = 47% | 5/9 = 56% |

(The locked column counts attempt-seconds from one second after the row's start, in that position at that moment. Eventual-finish columns use the second after each time mark; hazard uses the full bin.)

Same thing with the position held fixed (arm under chin and grip locked, 679 attempt-seconds, 32 finishes), finishes per second at risk: 0–4 s 1%, 4–8 s 3%, 8–12 s 9%, 12–20 s 5%, 20+ s 12%. Other positions: 1%, 4%, 11%, 2%, 0% (few at risk late).

Reading: **the per-second hazard rises, but the chance that a still-running attempt finishes is flat (about 41–52% everywhere, 45–56% when locked).** Attempts that last longer are not more or less likely to end in a finish; they just end sooner or later. That is what you'd see if fatigue and HP drain roughly cancel, or both are small. The late bins hold 9–24 attempts, so one fight moves them.

## 3. Finish rate by fatigue

Per-second logistic model (1-s bins, 1,350 attempt-seconds), 95% CIs from resampling whole fights (60 fights). Estimates are log-odds; OR = odds multiplier.

| Model | Time (per 10 s) | Fatigue (0 to 1) | Arm under chin |
|---|---|---|---|
| time only | +0.25 (OR 1.3), CI +0.12 to +0.80 | — | — |
| fatigue only | — | +2.0 (OR 7.7), CI +1.2 to +3.5 | — |
| position + time | +0.31, CI +0.18 to +1.02 | — | +1.5 |
| position + fatigue | — | +1.9 (OR 6.7), CI +1.1 to +3.8 | +1.3 |
| **position + time + fatigue** | **−0.19, CI −0.73 to +0.49** | **+2.5, CI +0.9 to +5.2** | +1.2 |

- The model's fatigue term is *negative* (the "0.6x": about −0.5 to −0.6 log-odds at full fatigue; 80% range ×0.13 to ×3.0 in odds, i.e. consistent with no effect). Here fatigue comes out **positive**. These are different questions: the model's term acts on the eventual-finish chance, which is flat in §2, while this fit is on the per-second hazard, which rises with time. A positive hazard coefficient is not evidence against fatigue.
- With time and fatigue both in, the time term flips sign and its CI crosses 0 (−0.73 to +0.49); the fatigue term stays positive with a CI that excludes 0 (+0.9 to +5.2). So squeeze-weighted seconds predict the per-second hazard better than plain seconds. But the defender gauge is built from the same squeeze formula (r = 0.94, §4), so that gain can't be credited to attacker fatigue or to HP drain.

## 4. Why they can't be separated

1. **Fatigue is mostly time.** Correlation of fatigue with seconds into the attempt: 0.75 (per second). Position and time explain 61% of its variance. The leftover comes only from my hand-set squeeze weights, not an observation.
2. **The defender's HP drain is the same curve.** Correlation between the model's CONSCIOUSNESS deficit (the defender's gauge) and attacker fatigue: **0.94** over 2,638 attempt-moments. Both are built from the same squeeze-seconds. Sign and size of each are priors; the data sees only their sum.
3. **Survivors** (long attempts that failed against a good defender) push the other way. Defender skill isn't labeled.
4. **Sample.** 74 of 119 rows come from the finish list (48 finished, 65%); 44 from candidate rounds (2 finished). Levels are therefore inflated, and the late-time hazard is shaped by how rounds were picked. Compare shapes, not levels.
5. **Start of the attempt is a label decision** (arm across the neck). The low first seconds can be setup, not fatigue or HP. The choke "biting" isn't labeled (MODEL_SPEC §4d).
6. 50 finishes. The fatigue CI is about ±1.3 log-odds with position alone and about −1.6/+2.7 once time is in; more rows of the same kind don't fix the overlap.

PREREG still bans time-held as a predictor in the primary study. This note is exploratory, about the live model only.

## 5. What labels we'd need

Aim: get HP drain and fatigue **measured separately**, so they stop being formulas of time.

1. 🔴 **Defender "fading" moment** (MODEL_SPEC Q-D1: arms drop, goes limp, ref steps in), and **"choke biting yes/no"**. This measures the HP side directly, so fatigue is left to explain what's left. Highest value, and the model asked for it already.
2. 🔴 **Attacker-side observables that are not time:** a timestamped **grip slip / re-grip / loosening** event; **attacker exertion before the lock** (seconds in back control before the choke, already `seconds_to_lock` from the K pass; fight minute; strikes or scramble just before). These vary independently of time held.
3. ⚪ **Squeeze visibly pausing** (attacker releases, then re-sets). Gives two attempts-in-one with a known rest between.
4. ⚪ **Random-fight rounds** (`random_10`) so the sample isn't finish-picked and survivors show up.

Rough size (**estimate**): the fatigue CI is about ±1.3 log-odds now. To tell −0.5 from 0 at 80% power you'd need a standard error near 0.18 against about 0.66 now (≈3.7× narrower), so roughly 14× the finishes (~700), and that assumes the overlap with time stays the same. Independent measures (items 1–2) are the way, not more rows alone. Even then, expect 100+ labeled long attempts with fading timed.

## 6. What to tell the model

- Keep the fatigue term as a **prior-driven, display-level** effect, flagged as not testable from labels. Don't tune it on this data.
- Don't read the positive time trend as "defender HP wins" or "fatigue is absent". Only "net, per second, rising".

**Your next action: decide whether to add the defender "fading" and "choke biting" fields (and a grip-slip timestamp) to the labeler. Until then, the model keeps fatigue as a prior.**
