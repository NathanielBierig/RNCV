# Detector: what CLIP's middle-square step cuts off (issue #15, 2026-12-08; archived, no change to the detector)

Script: [crop_loss_check.py](crop_loss_check.py) (read-only: it reuses the
detector's own `pair_crop`, pose model and thresholds, and changes nothing the detector uses). Per-frame numbers and
thumbnails stay local in `data/crop_loss/` (git-ignored, because they come from footage).

## What happens to each picture
The detector behind the 0.79 score sees only the **fighter crop**: a box around the pile of fighters with 25% margin.
CLIP's preparation step (printed from the real model with its `laion2b_s34b_b79k` weights) is `Resize(224)` on the short side, then
`CenterCrop(224 x 224)`. So the long side of every crop loses `1 - short/long` of its length, half at each end. A wide
crop loses its left and right edges. A tall crop loses its top and bottom.

## Sample
- 42 of the 58 fights. The other 16 no longer have their video on disk.
- 2,297 frames: every 2nd frame inside a labeled attempt (987 frames), every 16th frame outside (1,310). The CPU was
  shared with other jobs, so it ran on a sample.
- 113 frames the detector uses (4%) could not be matched. Almost all are from two `.webm` clips whose timestamps drift, so
  those two fights count for very little here.

## How much is cut

| | Inside attempts | Outside attempts |
|---|---|---|
| Typical frame (median) loses | **40%** of the long side | 37% |
| Worst 10% lose at least | 45% | 46% |
| Single worst | 69% | 70% |
| Frames losing more than 20% | 83% | 78% |
| Frames losing more than 30% | 70% | 65% |
| Wide crops (left/right edges cut) | 90% of frames, median cut 42% | 74%, median 39% |
| Tall crops (top/bottom cut) | 10% of frames, median cut 17% | 26%, median 28% |
| Nobody found, whole 16:9 frame used | 3% of frames (cut 44%) | 5% |

Per fight, the median cut inside attempts is 35% to 45% in three fights out of four (lowest 12%, highest 45%). It is a
constant feature of how the detector sees, not a problem in a few clips.

## Are heads or arms lost? (automatic count)
The pose model also marks head points (nose, eyes, ears) and arm points (elbows, wrists). Among the people in the pile,
inside attempts:
- 9% of the people whose head is visible in the crop have the whole head outside the kept square (12% of frames).
- 10% of visible arm points fall outside the square, and 26% of frames lose at least one arm point.

These counts **overstate the problem**. The pile often includes the referee or faces in the crowd, and their heads count
too (see the by-eye check). Treat them as an upper bound.

## By-eye check (frames inside attempts, kept square drawn on the crop)
**30 random frames.** One thumbnail failed to save, so 29 were checked.
- 25: both fighters' heads, the defender's neck and the choking arm are all inside the kept square. What gets cut is
  legs, backs, the referee and the background.
- 1: the defender's head is partly cut at the edge.
- 1: the choker's head and gripping hand are cut. This one is a real loss.
- 2: the crop is on the referee standing alone, so the fighters are not in the crop at all. This is a problem in finding
  the pile, not in the middle-square step.

**The 10 most-cut frames.**
- 8 are the referee-alone crop failure: tall crops of a standing referee.
- 1 loses the whole choke: both heads and the arm sit at the right edge, outside the square.
- 1 keeps the fighters. Its flagged heads were crowd faces.

**10 frames the automatic count flagged as "head lost".**
- 3 really lose a fighter's head, partly or fully. In all 3 it is the **choker's** head, which sits behind the
  defender's at the edge of a wide crop.
- 4 were heads of the referee, the crowd or a cameraman.
- 3 were referee-alone crop failures.

## What this means
- 🟡 **A lot of picture is thrown away**: about 40% of the width of a typical attempt frame.
- 🟢 **The part that matters for a choke is usually kept.** The defender's head and neck tend to sit near the middle of
  the pile. In the random check, both heads and the arm were inside the square in 25 of 27 frames where the crop found
  the fighters (95% range roughly 77% to 98%).
- 🔴 **The losses that do happen hit the choke itself.** It is mostly the choker's head and hands at the edge of wide
  crops. That was 2 of 27 frames, so somewhere between about 1 in 50 and 1 in 4 (95% range; small sample).
- 🔴 **Separate finding, out of scope for this ticket:** sometimes the crop locks onto the referee standing alone and
  misses the fighters entirely. That happened in 2 of 29 random attempt frames and was the cause of 8 of the 10
  most-cut frames. Full frames from three of these cases show the fighters clearly in the picture while the crop held
  only the referee (or the cage wall). Tall, heavily cut crops like these make up 9 of the 987 measured attempt frames
  (about 1%; a rough rule, so the real rate may be higher). Fixing the crop (for example, skipping a box that stands alone) may matter more than the square.

## Is step 2 worth it?
Step 2 would pad each crop to a square instead of cutting it, and optionally try a head-focused crop, then score with
the same leave-one-fight-out test.
- **Expected gain: small (estimate).** Padding keeps the edges but makes everything smaller in the 224-pixel picture: a
  wide crop's fighters would fill about 55-60% of the height instead of all of it. Most frames already keep the choke
  area.
- **Cost:** the pose model and CLIP would have to be run again on about 22,700 frames. On this shared CPU the pose
  model alone took about 2 seconds a frame, so roughly 12 hours or more (estimate). Only 42 of the 58 fights still
  have video, so the current detector would also need re-scoring on those same 42 fights for a fair comparison.
- **Frozen setup:** the detector and arm-reader setup were frozen in commit `31b0e2b` before the new-fight labels. Any
  better variant would be exploratory. Using it in the new-fight test would need the owner's decision and a dated
  PREREG amendment.
- **Recommendation:** worth one try if the owner wants it, because a few lost chokes are exactly the frames that count.
  Look at the referee-alone crop failure first or at the same time, since it is the bigger visible fault.

## Step 2 result (2026-12-08): fitting the whole crop in does not clearly help
Full table: [VARIANTS.md](VARIANTS.md). Script: [crop_variants.py](crop_variants.py). Same detector, same leave-one-fight-out
test, 42 fights with video (22,633 frames). The current version was re-scored on the same frames: 0.78 here versus 0.79
on all 58 fights. The re-extracted current features matched the cached ones exactly.

| Variant | Frame ROC-AUC (95% range) | Change vs current (95% range) |
|---|---|---|
| current: middle square | 0.78 (0.73 to 0.83) | - |
| pad: whole crop, grey bars | 0.80 (0.74 to 0.84) | +0.015 (-0.010 to +0.043) |
| wide: whole crop, real surroundings | 0.79 (0.74 to 0.84) | +0.012 (-0.014 to +0.035) |
| head: same-size square slid to the heads | 0.79 (0.74 to 0.84) | +0.011 (-0.011 to +0.031) |
| current + head side by side | 0.79 (0.73 to 0.83) | +0.005 (-0.008 to +0.018) |

- 🟡 **Every variant scores a little higher, by 0.005 to 0.015, but every difference's range includes zero.** With 42
  fights this is not a demonstrated gain. Four variants were tried and the best is picked after the fact, which makes
  the top one look a little better than it is.
- 🟢 **This matches step 1:** the cut throws away a lot of picture, but rarely the part that matters for a choke.
- **Recommendation:** keep the current detector. The frozen setup and the new-fight test do not change. If the
  detector is ever rebuilt, "pad" is a free, harmless switch worth re-testing then on more fights. The referee-only
  crop fault is still the more visible problem.

## Issue #15 "done when"
- 🟢 Loss measured (step 1, above).
- 🟢 Variant scores beside the current one, with 95% ranges, every variant listed (step 2, above). Footage stayed local.

## Follow-up: crops that hold only the referee (2026-12-08, measurement only)
Script: [referee_crop_check.py](referee_crop_check.py). Results and side-by-side pictures are local only, in
`data/crop_loss/`. The script ran one pose pass per frame on 594 frames from step 1: every tall crop (446) and 150 random
other attempt frames (a control). It compared the detector's crop rule with the existing fighter picker
(`src/two_fighters.py`: drop the crowd, junk skeletons and people who look like the referee by how much skin shows,
then keep the most-overlapping pair).

- 🔴 **The problem is real.** Of the 20 tall attempt frames flagged as "referee only", 15 really were the referee, with
  the fighters elsewhere in the picture (by eye). 3 had the referee standing over the fighters, and 2 were the fighters
  themselves. That is at least about 1.5% of all attempt frames (15 of the 987 measured in step 1), and probably more
  in frames that weren't tall crops.
- 🟢 **The picker fixes most of them.** On those 15 frames it put the crop on the fighters 11 times. The other 4 times
  it dropped everyone.
- 🔴 **But it breaks normal frames.** On the 150 random attempt frames, the skin test took the fighters for the
  referee in 40 frames (27%), so nothing was left. This happens behind cage mesh, in dim light and in close-ups. The
  18 control frames flagged "referee only" were all really the fighters (by eye). In 84 more frames it kept only one
  person. So the picker can't replace the detector's crop rule as it is.
- ⚪ **A safer rule to try next, without the skin test:** build the crop from the biggest group of people who touch or
  nearly touch each other (two or more), and ignore a person standing alone when such a group exists. The referee
  usually stands apart. The skin test would only break ties. This is not tested yet.

### The "group of touching people" rule (tested 2026-12-08)
Script: [group_crop_check.py](group_crop_check.py). It used the same 594 frames. Pose detections are now cached locally
(`data/crop_loss/dets/`), so other rules can be tried in seconds.

The rule: ignore the crowd and junk skeletons. Link people whose boxes overlap or nearly touch (a gap under 15% of the
taller one's height). Crop the biggest linked group of two or more. Only when nobody is linked, take the single person
who looks least like the referee.

- 🟢 **It fixes 12 of the 15 real referee-only attempt frames.** The skin-based picker fixed 11. The other 3 kept the
  old crop.
- 🟢 **It hardly touches normal frames.** Of 150 random attempt frames, it changed the crop in only 5 (3%), against
  about 80% for the picker. It never dropped everyone. 2 of the 5 became slightly worse (part of a fighter cut off) and
  3 stayed about the same (by eye).
- 🟡 **It doesn't help in standing exchanges** outside attempts. There the fighters are apart, so both rules crop one
  person, and the group rule sometimes ends up on the referee. That matters less for a choke detector, since those
  frames are only "no choke" examples.
- ⚪ **Not tested:** whether the detector scores better with this crop. That needs a re-extraction (about 6 hours,
  estimate) and would be exploratory: the detector is frozen for the new-fight test.
