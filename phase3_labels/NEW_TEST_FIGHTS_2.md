# Second new-fight test: the fights first labeled 2026-12-09 (issue #26)

The second clean test of the frozen vision parts (arm position reader frozen 2026-12-02; flattened reader and
choke-on light frozen 2026-12-08), with the same bars as the first test ([report](../reports/newfight_test.md)).
The first test, its lock and its report stay as they are.

**Which fights:** every labeled fight that is in none of the frozen training lists (`arm_frozen_fights.txt`,
`flattened_frozen_fights.txt`, the light's `choke_light_freeze.json`) and not in the first test
([NEW_TEST_FIGHTS.md](NEW_TEST_FIGHTS.md)). Labeling closed on 2026-12-09, so every attempt in these videos is
labeled. The 2 random-subset fights are not here: they were already in the frozen training lists.

**Choke-on light, clean fights only (owner, 2026-12-10, fixed before any score was seen):** the light is a fixed
model. It was trained on other fights of Oliveira, Sterling, Barcelos, Poirier and Saint Denis, so the light is scored
only on the 6 fights marked `yes` in the last column, on whole clips as in the first test. The two readers retrain
their frozen recipe without any attacker who appears here, so they score all 12 fights.

Run: `python -I research/attempt_clf/newfight_test.py --set 2 --dry-run`, then `--plumbing`, then `--run-once`
(once; it writes `reports/newfight_test2.md`, which is this test's one-run lock).

| File | Fight | Round(s) | Labeled | Choke-on light scored |
|---|---|---|---|---|
| `oliveira_chandler2_ufc309.mp4` | Charles Oliveira v Michael Chandler 2 | 3, 4 | yes | no (attacker in light training) |
| `sterling_yan2.mp4` | Aljamain Sterling v Petr Yan 2 | 2, 3 | yes | no (attacker in light training) |
| `sterling_dillashaw.mp4` | Aljamain Sterling v TJ Dillashaw | 1, 2 | yes | no (attacker in light training) |
| `barcelos_jackson.mp4` | Raoni Barcelos v Montel Jackson | 1, 2, 3 | yes | no (attacker in light training) |
| `poirier_chandler.mp4` | Dustin Poirier v Michael Chandler | 2, 3 | yes | no (attacker in light training) |
| `saintdenis_bonfim.mp4` | Benoit Saint Denis v Ismael Bonfim | 1 | yes | no (attacker in light training) |
| `sabatini_brito.mp4` | Pat Sabatini v Joanderson Brito | 3 | yes | yes |
| `petrino_prachnio.mp4` | Vitor Petrino v Marcin Prachnio | 2 | yes | yes |
| `evloev_dawodu.mp4` | Movsar Evloev v Hakeem Dawodu | 1 | yes | yes |
| `dellamaddalena_brown.mp4` | Jack Della Maddalena v Randy Brown | 1 | yes | yes |
| `borralho_oleksiejczuk.mp4` | Caio Borralho v Michal Oleksiejczuk | 2 | yes | yes |
| `pimblett_leavitt.mp4` | Paddy Pimblett v Jordan Leavitt | 2 | yes | yes |

Light timelines for this test are in `data/attempt_clf/choke_light/frozen2/` (local; same `apply` as the first test).
All six clips are AV1, so their frames were read through an ffmpeg pipe instead of OpenCV's own decoder (same
frames, checked pixel-identical on 2026-12-10).
