"""Choke-on light on a demo fight, with a version that never saw that fight (issue #22 step 3 prep, issue #14).

    %USERPROFILE%\\.venvs\\clip\\Scripts\\python -I research/attempt_clf/light_demo_fight.py <clip>

The frozen light (choke_light_freeze.json) was trained on most labeled fights, including some demo fights
(Oliveira v Gamrot is one). A demo should only show a part on a fight it never saw, as blind_demo.py already does for
the arm reader. This script:
  1. reads the clip at 1 frame/s with the frozen pipeline (choke_light_freeze.crops_1fps + Light.feats) and saves the
     CLIP features once: data/attempt_clf/choke_light/demo/<clip>_b16.npz (t, X, Xf);
  2. scores them with the frozen model (should match frozen/<clip>.npz) and with a LEAVE-OUT model: the frozen recipe
     and training fights minus this fight and every fight the same attacker attacks in; frozen cutoffs and fill;
  3. writes data/attempt_clf/choke_light/demo/<clip>_leaveout.npz (t, score, lit, filled), the same contract as
     frozen/<clip>.npz. Prints counts and lit runs; compares with nothing.
Nothing in frozen/ or the freeze note is touched. UFC pixels stay local (data/ is git-ignored).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/attempt_clf"), str(ROOT / "src"), str(ROOT / "tools")]
import choke_light_freeze as clf  # noqa: E402
import light_versions as lv  # noqa: E402

DEMO = clf.SP / "demo"


def runs(t, lit):
    out, s = [], None
    for x, v in zip(t, lit):
        if v and s is None:
            s = x
        if not v and s is not None:
            out.append((s, prev)); s = None
        prev = x
    if s is not None:
        out.append((s, prev))
    return out


def leaveout_fights(clip):
    """(fight id, dropped fights, training fights) of the leave-out light for this clip: the frozen training fights
    minus this fight and every fight the same attacker attacks in. blind_demo.py checks its file against this."""
    note = json.load(open(clf.FREEZE))
    rows = clf.label_rows()
    mine = [r for r in rows if r["video_url"] == clip]
    fid = mine[0]["fight_id"]
    att = {r["attacker"] for r in mine if r["sub_type"] == "rnc"}
    drop = {fid} | {r["fight_id"] for r in rows if r["sub_type"] == "rnc" and r["attacker"] in att}
    return fid, drop, set(note["train_fights"]) - drop


def main(clip):
    import attempt_clf as ac
    note = json.load(open(clf.FREEZE))
    DEMO.mkdir(parents=True, exist_ok=True)
    fcache = DEMO / f"{clip}_b16.npz"
    if fcache.exists():
        z = np.load(fcache); ts, X, Xf, last = z["t"], z["X"], z["Xf"], float(z["last"])
    else:
        ts, crops, last = clf.crops_1fps(ac.clip_path(clip))
        X, Xf = clf.Light().feats(crops)
        np.savez(fcache, t=ts, X=X, Xf=Xf, last=last)
    fid, drop, keep = leaveout_fights(clip)
    att = {r["attacker"] for r in clf.label_rows() if r["video_url"] == clip and r["sub_type"] == "rnc"}
    D = lv.frames(lambda f: f in keep, extra=False)
    P = lv.train(D, np.ones(len(D["y"]), bool))
    m = np.load(clf.MODEL)
    s_frozen = lv.score((m["mu"], m["sd"], m["w"], float(m["b"])), X, Xf)
    s_out = lv.score(P, X, Xf)
    res = {}
    for name, s in (("frozen", s_frozen), ("leaveout", s_out)):
        g, sm, filled = clf.timeline(ts, s, 0.0, last)
        lit = clf.lit_from(sm, filled, note["cutoff_on"], note["cutoff_off"])
        res[name] = (g, np.where(filled, note["fill_score"], sm), lit, filled)
    np.savez(DEMO / f"{clip}_leaveout.npz", t=res["leaveout"][0], score=res["leaveout"][1], lit=res["leaveout"][2],
             filled=res["leaveout"][3], train_fights=np.array(sorted(keep)))
    ref = np.load(clf.OUT / f"{clip}.npz") if (clf.OUT / f"{clip}.npz").exists() else None
    print(f"{clip}: fight {fid}, attacker(s) {sorted(att)}; leave-out model trained on {len(keep)} of "
          f"{len(note['train_fights'])} frozen training fights ({len(D['y'])} crops), dropped {len(drop & set(note['train_fights']))}")
    if ref is not None:
        print(f"  frozen rescore vs frozen/{clip}.npz: max |score diff| "
              f"{np.nanmax(np.abs(res['frozen'][1] - ref['score'])):.4f}, lit agree {np.mean(res['frozen'][2] == ref['lit']):.0%}")
    for name, (g, s, lit, filled) in res.items():
        print(f"  {name:9s}: {len(g)} s, {int(filled.sum())} filled, {int(lit.sum())} lit s, runs "
              f"{[(int(a), int(b)) for a, b in runs(g, lit)]}")
    print("  corr(frozen, leave-out) on unfilled seconds: "
          f"{np.corrcoef(res['frozen'][1][~res['frozen'][3]], res['leaveout'][1][~res['leaveout'][3]])[0, 1]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
