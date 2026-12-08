# RNCV Glossary

## Terms

**ROC-AUC**:
The chance that a randomly chosen positive gets a higher score than a randomly chosen negative. 0.5 is guessing.

**CLIP**:
A model trained to match pictures with captions. RNCV uses its picture half, unchanged (LAION-trained copy).

**Embedding**:
The list of numbers CLIP gives for one picture (512 here).

**Frozen**:
Not changed by the project's training.

**Weight**:
How much one input number pushes the score toward yes or no. Your labels set the weights.

**Keypoint**:
One marked spot on a body (x, y), such as an elbow. The project's pose models mark 17 per person.

**Pose model**:
A model that finds people, a box around each, and their keypoints.

**Fine-tuning**:
Continuing to train an already trained model on new examples. In RNCV only the pose model was fine-tuned.

**Prior**:
What you believe before looking at the data. In RNCV it comes from cards (pretend attempts) and starting multipliers.

**Multiplier**:
How much one detail multiplies the odds of a finish. x1.0 is no effect.

**HP**:
Defender HP: how much choking the defender has absorbed, a formula over the typed position and time. Not learned from the labels. On screen it stops at 5 until a finish, since it's an estimate that can run out before a fighter does.

**Brier score**:
Average squared gap between a predicted chance and what happened (1 or 0). Lower is better.

**Odds**:
Chance of yes divided by chance of no.
