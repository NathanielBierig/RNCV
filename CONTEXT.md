# RNCV

RNCV studies UFC rear-naked chokes: what makes one finish, and whether a computer can read that from video. This page defines the project's own words in plain English. General data-science terms are in [learning/GLOSSARY.md](learning/GLOSSARY.md).

## Language

### The choke

**Attempt**:
One rear-naked choke try. It starts when the attacker has the back and the choking arm is across the neck, clean and naked (nothing of the defender's, like a trapped arm, inside the choke), while the other hand works to lock it. Hand fighting, a seatbelt or reaching for the neck is not an attempt yet. It ends in a finish or a failure.
_Avoid_: choke, back take

**Back attack**:
One fighter controlling the other's back, with or without an attempt. Every attempt happens during a back attack, but many back attacks have no attempt.
_Avoid_: attempt (that needs the arm across the neck)

**Finish**:
An attempt that ends in a tap, a referee stoppage or the defender going unconscious. Any other ending (escape, position change, the bell) is a failed attempt. A finish belongs to the attempt, not the fight.
_Avoid_: success, submission, win

**Landmark**:
The moment 2 seconds into an attempt. The labeler pauses there and records the position before seeing how it ends. It gives every attempt the same fair starting line, so the study's main tests use the position at the landmark.
_Avoid_: snapshot, 2-s mark

**Change log**:
Changes in position after the landmark, noted with the time they happen (a grip switch, hooks lost). A second, follow-the-position analysis and the on-screen numbers use them. The main tests do not.

**Two-on-one**:
The defender has both hands on the choking arm, pulling it down or off the neck. One hand on the arm does not count.
_Avoid_: hand fight (any defending with the hands, a wider idea)

**Grip ladder**:
The attacker's grip at the landmark, ranked in three rungs: figure-four on top; two hands joined without the biceps anchor (palm-to-palm, gable, wrist pull) in the middle; no real lock (one arm, short choke) at the bottom. The study's fourth prediction is that each step up raises the chance of a finish.
_Avoid_: grip score, lock level

### The study

**Hypothesis**:
One of four predictions written down and frozen before the attempts that test them were labeled: arm under the chin, strong legs, the two-on-one and the grip ladder. The grip ladder was added later, so it's tested only on attempts labeled after it. Only these get the study's formal test.
_Avoid_: finding, result (a hypothesis isn't one until tested)

**Exploratory**:
Any pattern found by looking through the data, not predicted beforehand. It's a lead worth checking on new attempts, never proof.
_Avoid_: finding, discovery

### The readouts

**Finish chance**:
The attacker's on-screen number: how often attempts in the position visible right now end in a finish. It moves mainly when the position changes; time on its own barely moves it. It reads 100% at a finish.
_Avoid_: win probability, danger, odds (odds are a different way to write a chance)

**Defender HP**:
The defender's on-screen bar (HP for short): an estimate of how much blood still reaches the brain. It drains while a choke squeezes, faster when locked under the chin, and refills when the defender gets free. It never shows below 5 while the defender is still fighting, since some fighters keep going on empty, and drops to 0 only at a finish. It's set from published physiology for an average fighter, not learned from the labels.
_Avoid_: choke meter, air, consciousness, health bar

**Card**:
A plain-BJJ scenario with an expert's estimate of how often it finishes, used as a starting point for the finish chance. Each card counts like a few pretend attempts, so real labels outweigh it as they grow.
_Avoid_: prior (the general statistics word, in the learning glossary), rule

### The computer side

**Back-attack detector**:
The computer's first step (the detector for short): it watches broadcast video and flags moments when one fighter seems to be on the other's back. It's trained on attempts, but in practice it finds back attacks broadly and can't spot the moment a choke starts.
_Avoid_: attempt detector, choke detector

**False positive**:
A moment the detector flags that isn't inside a labeled attempt. The labels mark attempts, not back attacks, so some false positives may be real back attacks without a choke; how many isn't measured. Others are plain mistakes, like fighters close together but apart.
_Avoid_: false alarm, miss (the opposite: an attempt the detector didn't flag), error

**Arm position reader**:
The computer's second step. During an attempt, it looks at a close-up of the neck and guesses whether the choking arm is under the chin or over the jaw. It only makes sense once an attempt has started, works best when told where the attempt starts, and is still weak.
_Avoid_: arm reader, arm detector, grip reader (it reads only the arm's position)

**New-fight test**:
A one-time check of a frozen computer step on fights it has never seen, labeled without knowing how they ended. It starts with 4 fights, and more can be added before it runs. It's the clean score; scores on fights it was set up with run a bit too kind.
_Avoid_: holdout, validation (those also cover fights left out of training one at a time)
