# New-fight test: what to label (2026-12-02)

These fights are the clean test of the frozen arm reader: no model has trained on them. Load folder
`data/clips/to_label`. Label **every** rear-naked choke attempt, set the arm position at 2 s, and press **G** whenever
it changes. No K needed. Don't look up how a fight ended first.

**To do now (2026-12-08):** `data/clips/to_label` holds only these four:
- the 3 rows marked `no`;
- Costa v Durden (`check`).

Done and dropped videos were moved out (still on disk under `data/clips/ALL_TO_LABEL` or `data/clips/labeled`). Back-control marking (H key) is a separate list: `h_mark_back_attempts.csv`, folder `data/clips/to_h_mark`.

| File | Fight | Round | Labeled |
|---|---|---|---|
| `L55_dvalishvili_o'malley.mp4` | Merab Dvalishvili v Sean O'Malley | 3 | yes: watched, no RNC attempt (short back control only) |
| `L126_orolbai_musayev.mp4` | Myktybek Orolbai v Tofiq Musayev | 1 | yes: watched, no RNC attempt (short back control only) |
| `L208_almeida_lewis.mp4` | Jailton Almeida v Derrick Lewis | 2 | dropped: the file was not the real fight (deleted 2026-12-08), no usable video |
| `q99_costa_durden.mp4` | Alessandro Costa v Cody Durden | 2 | yes: one attempt, confirmed by the owner 2026-12-08 |
| `q35_rakhmonov_thompson.mp4` | Shavkat Rakhmonov v Stephen Thompson | 2 | yes: 2 attempts (owner, 2026-12-08) |
| `q33_nickal_brundage.mp4` | Bo Nickal v Cody Brundage | 2 | dropped: only a choppy fan edit with random zooms; not labeled (owner, 2026-12-08) |
| `q34_hernandez_kopylov.mp4` | Anthony Hernandez v Roman Kopylov | 2 | yes: 3 attempts (owner, 2026-12-08) |

Seven videos will likely give only a handful of attempts (estimate), too few for a firm score. More new fights are
needed to fill two hours.

Set **Labeled** to `yes` when every attempt in that video is labeled (a video with no attempt counts too: there is
no row in `labels.csv` to show it). Costa v Durden has one attempt labeled; set it to `yes` if that is all of it.

When every row says `yes` (or `dropped`), tell Claude. It saves the crops and features, then runs
`research/attempt_clf/newfight_test.py` **once** (all three vision parts together, issue #22), before these attempts
join training. Only the videos in this table are test fights. (`arm_reader.py --new` alone would also score other
labeled fights outside both lists, so it is not used for this test.)
