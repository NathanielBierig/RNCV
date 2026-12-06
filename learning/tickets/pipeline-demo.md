**Problem:** It is hard to explain the pipeline without seeing each step on a real fight.

Posted: https://github.com/NathanielBierig/RNCV/issues/14

**Scope:** a local script that shows, side by side for one clip: the full frame, the fighter crop, the middle square CLIP
actually sees, the score. The arm reader's path is shown separately: referee filtering, neck crop, score.
- Show only what the code really does. The detector has no referee filtering, and neither current pipeline uses
  skeletons; a skeleton overlay, if added, must be labelled as not used for the score.
- Check what the existing scripts in `tools/mvp/` already draw before writing new ones.
- Footage and the rendered video stay on the local machine: never committed or posted.
- No changes to models or scores.

**Done when:** one command renders the steps for a chosen local clip.
