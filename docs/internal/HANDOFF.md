# Handoff (2026-12-02)

**Goal:** present the computer-vision work to an engineer in 1 to 2 weeks (from 2026-12-02). Honest and defensible
beats a bigger number. The owner learns the code in a separate session: start at [CODE_TOUR.md](../CODE_TOUR.md), one
stop at a time, quizzing with the "Ask yourself" questions.

## Where it stands
- Results by stage and the owner's viewing notes: [CV_RESULTS.md](../../reports/CV_RESULTS.md).
- Arm reader frozen in commit `31b0e2b`. **Don't change its setup** before the new-fight test.
- Demo videos, local only (broadcast pixels): `data/mvp/L03_allen_ridder_scored.mp4` (scored; the owner's favorite
  way to judge it) and `..._arm.mp4`.
- Learning curve (`reports/learning_curve.md`): detector nearly flat (0.78 to 0.79), arm reader levels off at 0.72. Don't
  expect more labels of the same kind to move the scores much; try method changes (items 2 and 3 below).
- Parked and old material is in `archive/`.

## Next, in order
1. **One presentation page:** pipeline diagram, results table, what failed, the testing method.
2. **False-alarm test:** use the VICOS position classifier's "back control" to filter detector alerts. Fix the variants
   before looking: back score alone, detector alone, both combined; report all three. Never tested on UFC footage.
3. **Detector errors:** the owner sees confusion when fighters break apart but stay close.
4. **New-fight test:** after the owner labels [NEW_TEST_FIGHTS.md](../../phase3_labels/NEW_TEST_FIGHTS.md), run
   `tools/save_neck_crops.py`, then `research/attempt_clf/arm_reader.py --new` **once**. Few attempts expected.
5. Pose-geometry experiment for arm position, only if there is time.

## Cautions
- "False alarms" are measured against choke attempts only; K labels would separate real back control from mistakes.
- Before 2026-12-02 the science hypotheses were looked at early (raw tallies on 117 attempts, including data meant for
  H4). Any write-up of the science must say so.
- Never upload or send footage, crops or demo videos.
- `docs/internal/` BRIEF, HUMAN_TASKS and PROGRESS are only partly current.
