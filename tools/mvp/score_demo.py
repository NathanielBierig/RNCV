"""Test video that shows the computer's calls next to the hand labels, with a running score.

    python -I tools/mvp/score_demo.py [clip]     # data/mvp/<clip>_scored.mp4: LOCAL ONLY (broadcast pixels)

The computer gets no hand times; the labels are only drawn and used for scoring. Neither model trained on this
fight (arm_demo.reader_without, detector_live.scores). Default clip: the same rule as arm_demo.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script folder
import arm_demo as ad  # noqa: E402
from arm_demo import ac, ar, dl, events  # noqa: E402

W, H, VH = 1280, 940, 720
INK, DIM, ORANGE, BLUE, GREEN, RED, BG = ((235, 238, 242), (140, 150, 162), (249, 115, 22), (56, 189, 248),
                                          (74, 222, 128), (248, 113, 113), (13, 16, 22))
WORD = {1: "UNDER CHIN", 0: "OVER JAW"}


def main(name=None):
    data, eyes = ar.load_neck_crops(), ad.Eyes()
    rows, truth = data[0], data[6]
    clips = ad.clips_on_disk(rows)
    name = name or next(n for n, ks in clips.items() if {0, 1} <= {truth.get(k, -1) for k in ks})
    fight = rows[clips[name][0]]["fight_id"]
    # every labeled attempt of this clip, including ones without an arm label
    lab = sorted((float(r["video_time_start"]), float(r["video_time_end"]), truth.get(k, -1))
                 for k, r in rows.items() if r["video_url"] == name)
    t, p = dl.scores(name, fight)
    ev = events(t, p)
    lo, hi = max(0.0, lab[0][0] - 20.0), lab[-1][1] + 15.0
    predict = ad.reader_without(data, fight)

    # "not sure" band: same rule as arm_demo (the less confident half of the other fights)
    rows_, X, Xm, key, el, y, truth_ = data
    other = np.array([rows_[k]["fight_id"] != fight for k in key])
    their = {k: v for k, v in truth_.items() if rows_[k]["fight_id"] != fight}
    _, _, cs = ar.cross_validate(rows_, X[other], Xm[other], key[other], el[other], y[other], their,
                                 ar.attacker_groups(rows_, key[other]))
    margin = float(np.median(np.abs(cs - 0.5)))

    def call(vals):
        if not vals:
            return None
        m = np.mean(vals)
        return 1 if m >= 0.5 + margin else 0 if m <= 0.5 - margin else -1

    ev = [(a, b) for a, b in ev if b >= lo and a <= hi]
    reads = []
    for a, b in ev:
        reads += ad.read_span(eyes, predict, ac.clip_path(name), max(a, lo), min(b, hi))
    inside = lambda a, b, spans: any(s <= b and e >= a for s, e, *_ in spans)

    big, mid, small = ad.FONT(30), ad.FONT(22), ad.FONT(16)
    x_of = lambda s: 150 + (W - 175) * (min(max(s, lo), hi) - lo) / (hi - lo)

    def frame_panel(img, now):
        d = ImageDraw.Draw(img)
        d.rectangle((0, VH, W, H), fill=BG)          # the held final frame already has a panel
        on = any(a <= now <= b for a, b in ev)
        cur = next((x for x in lab if x[0] <= now <= x[1]), None)
        live = call([v for s, v in reads if now - ad.HISTORY <= s <= now]) if on else None
        y0 = VH + 8
        d.text((16, y0), "COMPUTER:", font=mid, fill=ORANGE)
        d.text((150, y0), "watching" if not on else "back attack, arm " + ("not sure" if live in (-1, None) else WORD[live]),
               font=mid, fill=INK)
        d.text((16, y0 + 30), "YOU:", font=mid, fill=BLUE)
        d.text((150, y0 + 30), "no choke" if cur is None else "choke attempt, arm " + WORD.get(cur[2], "unclear"), font=mid, fill=INK)
        if cur is not None:
            mark, col = ("FOUND IT", GREEN) if on else ("MISSED", RED)
            d.text((640, y0), mark, font=big, fill=col)
            if on and live in (0, 1) and cur[2] in (0, 1):
                d.text((820, y0), "arm RIGHT" if live == cur[2] else "arm WRONG", font=big, fill=GREEN if live == cur[2] else RED)
        elif on:
            d.text((640, y0), "no labeled choke here", font=mid, fill=DIM)

        # running score, only from what has already happened
        done = [x for x in lab if x[1] <= now]
        found = [x for x in done if inside(x[0], x[1], ev)]
        ended = [e for e in ev if e[1] <= now]
        false = [e for e in ended if not inside(e[0], e[1], lab)]
        right = wrong = unsure = 0
        for a, b, v in done:
            if v in (0, 1):
                c = call([s_ for s, s_ in reads if a <= s <= b])
                if c in (0, 1):
                    right, wrong = right + (c == v), wrong + (c != v)
                else:
                    unsure += 1
        d.text((16, y0 + 70), f"Chokes found {len(found)}/{len(done)}     False alarms {len(false)}/{len(ended)} alerts     "
                              f"Arm calls: {right} right, {wrong} wrong, {unsure} no call", font=mid, fill=INK)
        for yy, label, spans, col in ((y0 + 116, "you", lab, BLUE), (y0 + 148, "computer", ev, ORANGE)):
            d.text((16, yy - 2), label, font=small, fill=col)
            d.rectangle((x_of(lo), yy, x_of(hi), yy + 18), fill=(32, 37, 45))
            for s in spans:
                d.rectangle((x_of(s[0]), yy, max(x_of(s[1]), x_of(s[0]) + 3), yy + 18), fill=col)
        d.line((x_of(now), y0 + 110, x_of(now), y0 + 172), fill=INK, width=2)
        d.text((16, H - 24), "Neither model trained on this fight. One fight is an example, not the score: see reports/CV_RESULTS.md",
               font=small, fill=DIM)

    cap = cv2.VideoCapture(str(ac.clip_path(name)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = ad.ROOT / "data/mvp" / f"{ac.clip_path(name).stem}_scored.mp4"
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
    last, now = None, lo
    while True:
        ok, fr = cap.read()
        t_ = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or t_ > hi:
            break
        now = t_
        img = Image.new("RGB", (W, H), BG)
        img.paste(Image.fromarray(cv2.cvtColor(cv2.resize(fr, (W, VH)), cv2.COLOR_BGR2RGB)), (0, 0))
        frame_panel(img, now)
        last = img
        wr.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    if last is not None:                                 # hold the final score for 5 s
        img = last.copy()
        frame_panel(img, hi + 1)
        for _ in range(int(5 * fps)):
            wr.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        img.save(ad.ROOT / "data/mvp" / f"{ac.clip_path(name).stem}_scored_end.jpg")
    cap.release()
    wr.release()
    print("wrote", out, f"| {lo:.0f}-{hi:.0f} s | {len(lab)} labeled attempts, {len(ev)} detections")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]    # imports append --crop to argv
    main(args[0] if args else None)
