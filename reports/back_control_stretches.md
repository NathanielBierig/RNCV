# Back control vs real choke: what fires during labeled back-control stretches (2026-12-08)

Data: the owner's back-control stretches (labeler H key), `phase3_labels/back_control.csv`, and the attempts in
`phase3_labels/labels.csv`. Script: `research/attempt_clf/back_stretch_fire.py` (settings fixed in its header before
each run). Features and counts stay on the laptop (`data/back_stretch/`, git-ignored; no video pixels kept).

**Second run (evening of 2026-12-08), after the owner H-marked about 40 stretches.** It replaces every number from the
first run (that run had 4 stretches, 98% of them from one fight). Rules added before this run, in the script header:
- **Clean-test videos are left out:** every clip named in `phase3_labels/NEW_TEST_FIGHTS.md`. That drops the
  Hernandez–Kopylov and Rakhmonov–Thompson stretches (both hold labeled clean-test chokes), Dvalishvili–O'Malley, and the
  10-s Orolbai–Musayev stretch the first run counted. The clean test is run separately, once.
- **Leave-one-fight-out:** five of the H-marked fights were in the training data of both models. Each of those is scored
  by a detector and a light retrained without that fight (detector on 57 fights, light on 41). The light's cutoffs then
  come from the other 41 fights' out-of-fold choke seconds. This is a fairness fix, not tuning.
- **A clip's fight is read from `labels.csv`.** The `fight_id` and `round` columns of the new H-key rows are unreliable
  (see section 3).

**This is measurement only.** No cutoff, model or setting was changed, and none may be on these stretches.

## 1. The stretches

| Fight | Stretches | Back only | Back + choke (whole stretch) | Labeled chokes inside | In training? |
|---|---|---|---|---|---|
| Oliveira–Chandler 2 | 6 | 4 min 29 s | 3 min 30 s | 2 (2 escapes) | no |
| Covington–Masvidal | 10 | 1 min 7 s | 6 min 36 s | 7 (6 escapes, 1 position change) | yes: left out |
| Allen–de Ridder | 5 | 1 min 5 s | 4 min 13 s | 3 (1 escape, 2 position changes) | yes: left out |
| Chimaev–Usman | 1 | – | 4 min 37 s | 4 (1 escape, 3 position changes) | yes: left out |
| Du Plessis–Till | 3 | 1 min 55 s | 1 min 34 s | 4 (1 tap, 1 escape, 2 position changes) | yes: left out |
| Barcelos–Talbott | 5 | 22 s | 2 min 20 s | 4 (4 escapes) | yes: left out |
| Muhammad–Thompson | 2 | 1 min 9 s | – | none | no |
| **Total** | **32** | **about 10 min** | **about 23 min** | **24** | |

In total, about 33 minutes of back control from 7 fights, of which about 3 minutes are labeled choke seconds.
- One stretch was skipped by the fixed rule: Chandler 2's 0.6-s row at 1058.2 lies inside another stretch. It is back in
  the CSV after the earlier cleanup.
- Oliveira–Nurmagomedov had no back control.
- **Still far too little for a firm number:** 7 fights, a few back-takers, and per-fight results that differ a lot
  (below). Read it as a much better first look, not a measured false-alarm rate.

## 2. How often each fires

Detector = the app's live "BACK ATTACK DETECTED" gate (on at 0.40, off after 2 s below 0.25). Light = the CLIP
"choke on" light (out-of-fold cutoff rule, `reports/choke_light_fusion.md` row a). The light can only read seconds where
a neck crop was found, so it covers fewer seconds.
No labeled choke window falls inside a stretch marked back only (checked), so the back-only column holds no choke seconds.

**Pooled over all 7 fights:**

| Seconds of... | Detector: % of time on | Light: % of time on | Light: seconds it could read |
|---|---|---|---|
| Back control, no choke (back-only stretches plus the no-choke parts of back+choke stretches; 30 min) | **71%** | **69%** | 26 of 30 min |
| The labeled chokes (24 attempts, 3 min) | **86%** | **89%** | 2 of 3 min |

**Per fight** (% of time on: detector / light):

| Fight | Back only | Back, no choke, in back+choke stretches | Choke seconds |
|---|---|---|---|
| Oliveira–Chandler 2 | 100 / 96 | 100 / 100 | 100 / 100 |
| Allen–de Ridder | 100 / 74 | 93 / 79 | 100 / 100 |
| Du Plessis–Till | 70 / 54 | 99 / 86 | 100 / 90 |
| Barcelos–Talbott | 100 / 100 (22 s; light 3 s) | 88 / 54 | 90 / 91 |
| Covington–Masvidal | 53 / 62 | 40 / 61 | 72 / 89 |
| Muhammad–Thompson | 47 / 32 | – | – |
| Chimaev–Usman | – | 33 / 28 | 61 / 56 |

Alarm counts are in `data/back_stretch/summary.json`. They are left out here because the lights often stay on for
minutes, and missing neck crops split one long on-period into several alarms.

### Honest read
- 🔴 **Neither the detector nor the light separates plain back control from a choke well.** In back control with no
  choke, both are on about 70% of the time. During the chokes they are on about 86–89%. The gap is real but small. In a
  live app, the detector's "BACK ATTACK DETECTED" would be showing for most of any long back ride.
  - For scale: the light's "on" cutoff is set so that it lights about 70% of real choke seconds. In plain back
    control it lit 69%, about as often as it is designed to during a real choke.
- 🟡 **It depends a lot on the fight.**
  - On Chandler 2, Allen–de Ridder and Du Plessis–Till, both are on almost all the time, choke or not.
  - On Chimaev–Usman and Covington–Masvidal (the two fights with the most back time), the detector is on 33–53% of
    no-choke back control but 61–72% of choke seconds. There, a choke does push it up.
  - Muhammad–Thompson, back only, never in training: detector 47%, light 32%.
- 🟡 This answers the first run's open question in part. The high firing is **back control in general**, not just one
  upload: it shows up across several fights, though not equally strongly in all.
- 🟡 Five of the seven fights were scored by models retrained without them. Those models still saw other fights of the
  same fighters (for example Oliveira's other fights), so a familiarity effect is not ruled out. Not tested.
- ⚪ **What would make this firm:** more fights and back-takers, especially back-only minutes from fights never used in
  training (only Chandler 2 and Muhammad–Thompson are that today).
- Nothing was tuned. Teaching the detector to tell a choke from back control would mean training on back-control
  stretches as negatives. That is an "improve the detector" step (issue #22's improve phase, on training fights), not
  something to do on these numbers.

Raw numbers: `data/back_stretch/summary.json` (local only).

## 3. Housekeeping found today

### Labeler: the H key copies the previous fight's id and round
In the new `back_control.csv` rows, `fight_id` and `round` often belong to the fight loaded before. Du Plessis–Till
rows carry Chimaev–Usman's id, the first Covington–Masvidal rows carry Muhammad–Thompson's id, and Allen–de Ridder and
Covington–Masvidal list one round for stretches that span most of the video. The video name and times look right.
This script ignores those two columns. The CSV was not edited; the labeler should be fixed before more H-marking.

### Almeida–Lewis video (`L208_almeida_lewis.mp4`) is the wrong video
- The file opens and decodes fine (7 min 53 s, 29 fps), but it is a **294 × 640 portrait phone screen recording** of
  someone scrolling fighter-stats web pages (a stats page, then the UFC event page for the bout). There is no fight
  footage in it. That is why it "doesn't work", and why it is only about 10 MB.
- The download log records it as an official regional UFC channel upload titled like the event; the title was
  misleading.
- 🟢 Done (owner's OK, 2026-12-08): moved to the Recycle Bin from `data/clips/to_label/` and
  `data/clips/ALL_TO_LABEL/`. The owner found no real copy, so Almeida–Lewis drops out of the clean test for now.
  `phase3_labels/NEW_TEST_FIGHTS.md` still lists it.

### Costa–Durden clock (`q99_costa_durden.mp4`, round 2 tap)
- The scoreboard clock is visible and runs 1:1 with the video, with no cut between the two checks:
  - round 2 clock turns 3:00 → 2:59 at video 493.76 s, and 2:59 → 2:58 at 494.77 s (one second apart);
  - 2:42 → 2:41 at video 511.78 s: 18.02 s of video for 18 s of clock.
- So round-2 elapsed time = video time − 433.76 s (±0.05 s). The attempt (video 494.58–512.36) is round 2, 1:00.8–1:18.6.
- Edit to its row (fight `1b6a3b0d27654d3e`), **applied with the owner's OK** (2026-12-08):
  - `attempt_start_s` empty → **60.8**
  - `attempt_end_s` empty → **78.6**
  - `fight_time_s` empty → **360.8** (round 1 = 300 s)
  - Rounding: these count the moment the display turns 3:00 → 2:59 as 60.0 s elapsed. The labeler's C key takes
    "300 − shown time" at whatever moment you pause, so a C-synced label would read 0–1 s later (60.8–61.8). Either is
    within the labels' usual precision. Use the labeler's convention instead if you prefer to match other rows.
  - `notes`: "found via back control queue; no_clock; label_min=4.1" → "found via back control queue; label_min=4.1"
- Nothing about the video times needs fixing: the video and clock agree.

### Crops saved for the 3 new attempts (prep for the clean test, nothing scored)
- 🟢 Neck crops (what the arm reader's `--new` run needs) were saved with `tools/save_neck_crops.py`, unchanged, for
  the two clips that had none. Expected is 4 crops/s from 2 s before each attempt to 1 s after it.
  - Costa–Durden tap: 80 crops (window ~20.8 s).
  - Oliveira–Chandler 2, round 3 escape: 38 crops (window ~9.3 s).
  - 🔴 **Oliveira–Chandler 2, round 4 escape: only 7 crops** (window ~21.5 s, so ~86 expected), all in its last 1.5 s.
    Spot check of 6 frames: the video seeks correctly, but in this dark, through-the-cage view the pose model finds
    nobody, or scores both fighters as the **referee** (0.78–0.95, cutoff 0.6), so no neck square is cut. The arm reader
    would read this attempt from its last second and a half only, and the label is at 2 s. Treat it as unscoreable
    unless the referee test is fixed first. That fix is a #22 "improve the readers" item, done before the freeze and
    tested on training fights only.
- 🟡 Skeletons and tight crops: not run by this session. The pose script's owner fixed its bug during this run and is
  now running it on every clip in `data/crops/`, which includes these two new clips, so they should get skeletons and
  then tight crops from that job. Not checked to completion.
- ⚪ Pair-crop features for the flattened reader (`data/attempt_clf/clips_crop/`): not made. That folder is the detector's
  training set. Note that any rerun of `attempt_clf.py --crop` will now extract and train on these fights anyway,
  because they are in `labels.csv` and on disk. Exclude them first (see the heads-up below).

### Pose script bug (fixed by its owner during this run)
- `research/attempt_clf/save_crop_poses.py` had never written a pose file: its save call clashed with numpy's own
  `file` argument. Its session has since renamed the key (`fname=`) and is re-running it in 2 shards.

### Heads-up for the clean test
Now that neck crops exist in `data/crops/` for Oliveira–Chandler 2 and Costa–Durden, every harness that scans that folder
will pick these test fights up. That includes the `choke_light_*` scripts, `flag_back_attempts.py`, `factor_neck.py` and
the arm reader's normal cross-validation run (its `--new` run already keeps new fights out of training). The detector's
`attempt_clf.py --crop` also picks up any labeled clip on disk. `choke_light_fusion.py` will also stop with a missing-path error, because their crops have no
cached CLIP features. The same happens for crops other sessions re-saved today: most old clips now have 2–15% more
crops than the light's feature cache, and some much more (one clip about 3×) (this script trains only on the cached crops). Before the next run of any of those, make the clean-test fights an explicit exclusion.

## 4. Next long back-control fights to get (owner downloads)
From `phase3_labels/back_control_long_queue.csv` (59 rounds). Fights already in `labels.csv` or `back_control.csv`
are left out, and the list is sorted by control time with long back-riders (Sterling, Brazilian grapplers) first.
"Control" is UFC Stats ground control, so not all of it is back control (estimate: most of it is, for these riders).

| Fight | Round(s), control | Why |
|---|---|---|
| Jailton Almeida v Derrick Lewis (2023-11-04) | R1 4:36, R2 4:19 | Two long rounds; the file on disk is the wrong video (above) |
| Aljamain Sterling v TJ Dillashaw (2022-10-22) | R1 4:20, R2 2:46 | Sterling, as the owner asked; two rounds |
| Aljamain Sterling v Youssef Zalal (2026-04-25) | R4 4:16 | Sterling; one long round |
| Charles Oliveira v Tony Ferguson (2020-12-12) | R1 3:35, R3 3:59 | Two long rounds, a known back-taker |
| Isaac Dulgarian v Brendon Marotte (2024-09-07) | R1 4:57 | Longest control in the whole queue |

- 🔴 **Source problem:** none of these 5 has an official YouTube upload; the queue marks all of them "needs another
  legal source". The only 2 queue rows with an official upload are Pantoja–Royval R4 (a "Fight Day Focus" show) and
  Allen–Duncan R2 (a "Behind the Scenes" show), and neither is a full round.
  - Pantoja–Royval is also the pipeline demo's fight. Adding it to `labels.csv` would break the demo's "never trained on
    this fight" claim, so leave it out.
- **No download needed:** long-control rounds already on disk but not yet H-marked, from the HUMAN_TASKS list:
  Muhammad–Thompson R2 (4:11, `skipped/`), Vinicius Oliveira–Nurmagomedov R3 (3:34), Oliveira–Chandler 1 R1, and the
  five already-labeled rounds (Allen–Ridder R4, Barcelos–Talbott R1, Chimaev–Usman R1, Covington–Masvidal R3,
  Plessis–Till R1).
  - Those five already have labeled chokes, so they would add **back+choke** stretches, which is where the data is
    thinnest (2 today).
  - They are training fights for the detector and the light. 🟢 Done in the second run: the owner H-marked them and
    they were scored leave-one-fight-out (section 2).
