"""End to end: detector finds a back attack, the arm reader says under the chin / over the jaw. No hand times.

    python -I tools/mvp/arm_demo.py --score        # reports/arm_pipeline.md
    python -I tools/mvp/arm_demo.py --demo         # data/mvp/<clip>_arm.mp4: LOCAL ONLY (broadcast pixels)

Neither model trains on the fight it reads; the arm reader also drops every fight of the same attacker.
Demo clip rule, fixed before looking at any output: among labeled clips on disk with both answers (under and
over) among their attempts, the first by file name; --demo <clip> overrides.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "tools/mvp", "src", "research/model", "research/attempt_clf")]
import arm_reader as ar  # noqa: E402
import attempt_clf as ac  # noqa: E402
import detector_live as dl  # noqa: E402
from auto_demo import events  # noqa: E402
from referee import referee_score  # noqa: E402
from save_neck_crops import REF_THR, SIZE, neck_square  # noqa: E402
from yolo_pose_onnx import YoloPoseOnnx  # noqa: E402

FPS_READ, HISTORY = 4.0, 3.0
FONT = lambda s: ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", s)


class Eyes:
    """Pose model -> head/neck crop -> CLIP features, as tools/save_neck_crops.py and factor_neck.py do it."""

    def __init__(self):
        import open_clip
        self.det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
        self.clip, _, self.prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.clip.eval()

    def features(self, frame):
        import torch
        k, s = self.det(frame, nms_thr=0.65, score_thr=0.25)
        b = self.det.last_boxes
        fighters = [j for j in range(len(b)) if referee_score(frame, k[j], s[j]) <= REF_THR]
        if not fighters:
            return None
        top = b[fighters[0]]
        keep = [j for j in fighters if not (b[j][2] < top[0] or b[j][0] > top[2] or b[j][3] < top[1] or b[j][1] > top[3])][:2]
        sq = neck_square(k, s, b, keep)
        if sq is None:
            return None
        cx, cy, half = sq
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        crop = cv2.resize(frame[y0:y1, x0:x1], (SIZE, SIZE))
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            e = self.clip.encode_image(torch.stack([self.prep(img), self.prep(img.transpose(Image.FLIP_LEFT_RIGHT))])).float()
        return (e / e.norm(dim=-1, keepdim=True)).numpy()


def reader_without(data, fight):
    """The frozen arm reader trained without this fight and without its attackers."""
    rows, X, Xm, key, el, y, _ = data
    attackers = {r["attacker"] for r in rows.values() if r["fight_id"] == fight}
    tr = (y >= 0) & (el >= 0) & np.array([rows[k]["fight_id"] != fight and rows[k]["attacker"] not in attackers for k in key])
    m = ar.LogisticRegression(C=ar.C, max_iter=3000, class_weight="balanced")
    m.fit(np.vstack([X[tr], Xm[tr]]), np.r_[y[tr], y[tr]])
    return lambda f: float(m.predict_proba(f)[:, 1].mean())


def read_span(eyes, predict, path, lo, hi):
    """[(video time, P(under chin))] at FPS_READ between lo and hi."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, lo - 2.0) * 1000)
    out, nxt = [], lo
    while True:
        ok = cap.grab()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or t > hi:
            break
        if t < nxt:
            continue
        nxt = t + 1 / FPS_READ
        f = eyes.features(cap.retrieve()[1])
        if f is not None:
            out.append((t, predict(f)))
    cap.release()
    return out


def clips_on_disk(rows):
    by = {}
    for k, r in rows.items():
        by.setdefault(r["video_url"], []).append(k)
    return {n: ks for n, ks in sorted(by.items())
            if ac.clip_path(n).exists() and (ROOT / "data/attempt_clf/clips_crop" / f"{n}.npz").exists()}


def score():
    data, eyes = ar.load_neck_crops(), Eyes()
    rows, truth = data[0], data[6]
    f, t, s, total, missed, unread = [], [], [], 0, 0, 0
    for name, keys in clips_on_disk(rows).items():
        keys = [k for k in keys if truth.get(k, -1) >= 0]
        if not keys:
            continue
        fight = rows[keys[0]]["fight_id"]
        ev = events(*dl.scores(name, fight))
        predict = reader_without(data, fight)
        for k in keys:
            total += 1
            a, b = float(rows[k]["video_time_start"]), float(rows[k]["video_time_end"])
            hit = next((e for e in ev if e[0] <= b and e[1] >= a), None)
            if hit is None:
                missed += 1
                continue
            got = read_span(eyes, predict, ac.clip_path(name), hit[0] + ar.WINDOW[0], hit[0] + ar.WINDOW[1])
            if not got:
                unread += 1
                continue
            f.append(fight); t.append(truth[k]); s.append(np.mean([p for _, p in got]))
        print(name, len(t), flush=True)
    m = ar.score_summary(np.array(f), np.array(t), np.array(s))

    rows_, X, Xm, key, el, y, truth_ = data
    cf, ct, cs = ar.cross_validate(rows_, X, Xm, key, el, y, truth_, ar.attacker_groups(rows_, key))
    order = np.argsort(-np.abs(cs - 0.5))
    table = ["| Share of attempts it answers (most confident first) | Accuracy | Always saying the common answer, same attempts |",
             "|---|---|---|"]
    for share in (1.0, 0.75, 0.5, 0.25):
        i = order[:int(round(share * len(order)))]
        table.append(f"| {share:.0%} ({len(i)}) | {((cs[i] > 0.5) == ct[i]).mean():.0%} | {max(ct[i].mean(), 1 - ct[i].mean()):.0%} |")
    text = "\n".join([
        "# Arm reader inside the whole pipeline", "",
        "Generated by `tools/mvp/arm_demo.py --score`.", "",
        ar.report_section("From the detector's start (no hand times)", m),
        f"Of {total} attempts on clips still on disk: {missed} had no detection, {unread} had no readable heads, "
        f"{m['n']} were scored. Compare with `reports/arm_reader.md`, where the start time is given by hand.", "",
        "## Confident calls only (hand-given start)", "", *table, ""])
    (ROOT / "reports/arm_pipeline.md").write_text(text, encoding="utf-8")
    print(text)


def demo(name=None):
    data, eyes = ar.load_neck_crops(), Eyes()
    rows, truth = data[0], data[6]
    clips = clips_on_disk(rows)
    name = name or next(n for n, ks in clips.items() if {0, 1} <= {truth.get(k, -1) for k in ks})
    fight = rows[clips[name][0]]["fight_id"]
    path = ac.clip_path(name)
    ev = events(*dl.scores(name, fight))
    if not ev:
        raise SystemExit(f"{name}: the detector fired nowhere")
    predict = reader_without(data, fight)
    # "not sure" band: the less confident half of the OTHER fights' cross-validated attempts
    rows_, X, Xm, key, el, y, truth_ = data
    other = np.array([rows_[k]["fight_id"] != fight for k in key])
    their_truth = {k: v for k, v in truth_.items() if rows_[k]["fight_id"] != fight}
    _, _, cs = ar.cross_validate(rows_, X[other], Xm[other], key[other], el[other], y[other], their_truth,
                                 ar.attacker_groups(rows_, key[other]))
    margin = float(np.median(np.abs(cs - 0.5)))
    LOW, HIGH = 0.5 - margin, 0.5 + margin
    lo, hi = max(0.0, ev[0][0] - 5.0), min(ev[-1][1] + 5.0, max(0.0, ev[0][0] - 5.0) + 150.0)
    reads = []
    for a, b in ev:
        if a < hi:
            reads += read_span(eyes, predict, path, a, min(b, hi))
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(3)), int(cap.get(4)))
    out = ROOT / "data/mvp" / f"{path.stem}_arm.mp4"
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000)
    big, small = FONT(max(18, size[1] // 24)), FONT(max(13, size[1] // 40))
    while True:
        ok, fr = cap.read()
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or now > hi:
            break
        img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        on = any(a <= now <= b for a, b in ev)
        recent = [p for t, p in reads if now - HISTORY <= t <= now]
        if not on:
            line = "watching"
        elif not recent:
            line = "arm: can't see the heads"
        else:
            p = float(np.mean(recent))
            line = ("arm: UNDER CHIN" if p >= HIGH else "arm: OVER JAW" if p <= LOW else "arm: not sure") + f"   (score {p:.2f})"
        h = size[1] // 24
        d.rectangle((0, 0, size[0], int(h * 3.4)), fill=(13, 16, 22))
        d.text((16, 8), "BACK ATTACK DETECTED" if on else "RNCV", font=big, fill=(249, 115, 22) if on else (140, 150, 162))
        d.text((16, 8 + int(h * 1.2)), line, font=big, fill=(235, 238, 242))
        d.text((16, 8 + int(h * 2.4)), f"neither model trained on this fight. Calls only below {LOW:.2f} or above {HIGH:.2f}; the score is not a probability", font=small, fill=(140, 150, 162))
        wr.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    cap.release(); wr.release()
    print("wrote", out, f"| clip {name} | {len(ev)} detections | {lo:.0f}-{hi:.0f} s")


if __name__ == "__main__":
    if "--score" in sys.argv:
        score()
    else:
        rest = [a for a in sys.argv[1:] if not a.startswith("--")]
        demo(rest[0] if rest else None)
