# New-fight test: what to label (2026-12-02)

These fights are the clean test of the frozen arm reader: no model has trained on them. Load folder
`data/clips/to_label`. Label **every** rear-naked choke attempt, set the arm position at 2 s, and press **G** whenever
it changes. No K needed. Don't look up how a fight ended first.

| File | Fight | Round |
|---|---|---|
| `L55_dvalishvili_o'malley.mp4` | Merab Dvalishvili v Sean O'Malley | 3 |
| `L126_orolbai_musayev.mp4` | Myktybek Orolbai v Tofiq Musayev | 1 |
| `L208_almeida_lewis.mp4` | Jailton Almeida v Derrick Lewis | 2 |
| `q99_costa_durden.mp4` | Alessandro Costa v Cody Durden | 2 |

Four videos will likely give only a handful of attempts (estimate), too few for a firm score. More new fights are
needed to fill two hours.

When you're done, tell Claude. It saves the crops and runs
`research/attempt_clf/arm_reader.py --new` **once**, before these attempts join training.
