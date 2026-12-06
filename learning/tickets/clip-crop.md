**Problem:** CLIP's preparation step resizes the short side to 224 and keeps only the middle square

Posted: https://github.com/NathanielBierig/RNCV/issues/15
(`research/attempt_clf/attempt_clf.py`, lines 122 and 154), so the ends of a wide fighter crop are cut off. How often a
head or choking arm is lost has not been measured.

**Scope (detector only):**
1. Measure how much of each fighter crop is cut, and check a sample by eye for lost heads or arms.
2. If it matters, compare against padding to a square (and optionally a head-focused crop), same leave-one-fight-out
   protocol and same fights. Report every variant tried.

The arm reader is frozen for the new-fight test and is not changed.

**Done when:** the loss is measured and, if tested, the variants' scores are reported beside the current one with ranges.
Footage stays local.
