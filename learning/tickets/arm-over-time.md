Posted: https://github.com/NathanielBierig/RNCV/issues/16

**Problem:** an attempt can start with the arm over the jaw and get under the chin later. The arm reader reduces each
attempt to one answer: its score averages seconds 1 to 4 and is compared with the label at second 2
(`research/attempt_clf/arm_reader.py`, lines 55-56 and 80-87). Later changes never count. The owner considers this
unacceptable and saw it often while labeling.

**What the labels record today** (counted 2026-12-04, `labels.csv`, excluded rows left out, 119 attempts): 101 last
longer than 4 s; 81 under the chin throughout, 23 over the jaw throughout, 4 over then under, 7 under then over, 4 with
neither. The 4 recorded over-to-under changes are fewer than the owner remembers.

**This ticket is design first. No code or model change until the owner picks an approach.**

Questions:
1. Do the labels capture the changes and their times? Re-check a sample of long attempts.
2. What should the output be: a position for every moment, the time the arm gets under, or whether it ever does?
3. How is that scored, especially around the moment of change and with so few changing attempts?
4. Options to compare, cheapest first: per-moment scores from the current reader over the whole attempt; smoothing that
   output over time; a new model that reads a sequence of frames (possible v0.9).
5. What does the finish model need from it?

**Constraints:** `arm_reader.py` is frozen as of 2026-12-02 for the new-fight test; a change is a new dated version and
must not spoil that test. Budget $0, no GPU on the laptop, footage never leaves it.

**Done when:** a short written proposal with a recommendation and the labeling it would need, approved by the owner.
