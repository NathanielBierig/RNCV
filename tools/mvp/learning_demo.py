"""Second video: the learning process (original plan -> what failed -> the pivot -> the smaller jobs that work).

    "%USERPROFILE%\\.venvs\\ufc-cv\\Scripts\\python.exe" -I tools/mvp/learning_demo.py

Same look as the first video (tools/mvp/blind_demo.py, output pantoja_asakura_r2_b_v4.mp4): it IMPORTS blind_demo and reuses its
Show class (play / white / logo), fonts, colours, drawing layers, and its ffmpeg encode. Only new things: the skeleton stills
(real output of the project's pose model on the archived review frames in data/pose_review/frames) and the script of cards.
No result scores on screen; the live detector / arm-reader readouts are captioned 'early number'.
Output: data/mvp/pantoja_asakura_r2_b_learning.mp4. LOCAL ONLY (broadcast pixels, data/ is git-ignored).
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/mvp")]
import blind_demo as bd  # noqa: E402  (also puts src/ etc. on sys.path)
from blind_demo import AMBER, INK, MUTED, WHITE, F, H, W  # noqa: E402

CLIP = ROOT / "data/clips/demos/pantoja_asakura_r2_b.mp4"
OUT = ROOT / "data/mvp/pantoja_asakura_r2_b_learning_v3.mp4"
FRAMES = ROOT / "data/pose_review/frames"
# review frames (archive/research/pose_review/eval.csv: clean views where no pipeline got both fighters right)
STILLS = ["r01_mid", "r04_mid", "r07_end", "r16_end", "r03_mid"]   # last one is the frozen example
EARLY = "early number"


def pill(d, tag):                       # same pill as blind_demo.Show.layered
    d.rounded_rectangle([60, 130, 60 + int(d.textlength(tag, font=F["tb"])) + 40, 182], 16, fill=(0, 0, 0, 170))
    d.text((80, 140), tag, font=F["tb"], fill=WHITE + (255,))


def skeleton_stills(S, names, each, tag):
    from yolo_pose_onnx import YoloPoseOnnx
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    prev = None
    for n in names:
        fr = cv2.imread(str(FRAMES / f"{n}.jpg"))
        if fr.shape[:2] != (H, W):                             # some review frames are other sizes: fit on black
            sc = min(W / fr.shape[1], H / fr.shape[0])
            small = cv2.resize(fr, (int(fr.shape[1] * sc), int(fr.shape[0] * sc)))
            fr = np.zeros((H, W, 3), np.uint8)
            y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
            fr[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        k, s = det(fr, nms_thr=0.65, score_thr=0.25)          # the same model and settings as the first video
        img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        for j in range(len(k)):
            bd.skeleton(d, k[j], s[j], (WHITE, AMBER, (255, 140, 70))[j % 3])
        if tag:
            pill(d, tag)
        cur = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        for i in range(int(each * S.fps)):
            S.emit(cv2.addWeighted(prev, 1 - (i + 1) / 5, cur, (i + 1) / 5, 0) if prev is not None and i < 4 else cur)
        prev = cur
    return prev


HUD_CLIP = ROOT / "data/mvp/pantoja_v07c_demo.mp4"      # existing finish % + choke-meter render (tools/mvp/demo.py --model v07c)


def still_freeze(S, img, head, sub, dur):
    """blind_demo.Show.freeze, but on an already-drawn still: dim it, fade the heading in on the left."""
    n = int(dur * S.fps)
    for k in range(n):
        a = min(1.0, k / (0.6 * S.fps))
        im = Image.fromarray(cv2.cvtColor((img * (1 - 0.62 * a)).astype(np.uint8), cv2.COLOR_BGR2RGB)).convert("RGBA")

        def draw(d):
            d.text((120, H // 2 - 150), head, font=F["h"], fill=WHITE + (255,))
            y = H // 2 - 20
            for line in sub.split("\n"):
                d.text((124, y), line, font=F["s"], fill=(215, 220, 228, 255))
                y += 52
        im = Image.alpha_composite(im, bd.text_layer(draw, min(1.0, max(0.0, (k - 0.25 * S.fps) / (0.6 * S.fps)))))
        S.emit(cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR))


def typed_state(row, t):
    """Plain-English typed state at clip time t (from the hand labels of this attempt)."""
    import demo
    start, end = float(row["video_time_start"]), float(row["video_time_end"])
    if t < start:
        return None
    if t > end:
        return ["Out cold"]
    st = demo.state_at(row, t - start)
    grip = {"figure_four": "Figure-four", "palm_to_palm": "Palm-to-palm", "gable": "Gable grip", "wrist_pull": "Wrist pull"}.get(st.get("rnc_style"), "")
    arm = {"under_chin": "under the chin", "over_jaw": "over the jaw"}.get(st.get("choke_arm_position"), "")
    lines = [f"{grip}, {arm}" if grip else f"Arm {arm}"]
    if st.get("defender_two_on_one") == "True":
        lines.append("Two-on-one")
    if st.get("control") == "body_triangle":
        lines.append("Body triangle")
    return lines


def insert_clip(S, path, a, b, row=None, header="Typed state"):
    """Cut [a, b) s from an already-rendered demo video (its time = clip time), scale it to the frame and, if a label row
    is given, put a callout with the typed state in the right middle of the picture (amber for 1 s after it changes)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * fps))
    last, changed = None, -9
    for i in range(int((b - a) * fps)):
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_CUBIC)
        lines = typed_state(row, a + i / fps) if row is not None else None
        if lines:
            if lines != last:
                last, changed = lines, a + i / fps
            img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
            d = ImageDraw.Draw(img, "RGBA")
            col = AMBER if a + i / fps - changed < 1.2 else WHITE
            w = max(d.textlength(s, font=F["s"]) for s in lines) + 48
            x1 = 1380                                          # right edge of the picture (the demo's own panel starts at ~1416)
            y0 = H // 2 - 40
            d.rounded_rectangle([x1 - w, y0, x1, y0 + 56 + 52 * len(lines)], 22, fill=(0, 0, 0, 190))
            d.text((x1 - w + 24, y0 + 14), header.upper(), font=F["xs"], fill=bd.GREY + (255,))
            for k, s in enumerate(lines):
                d.text((x1 - w + 24, y0 + 46 + 52 * k), s, font=F["s"], fill=col + (255,))
            fr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        S.emit(fr)
    cap.release()


def render():
    row = next(r for r in csv.DictReader(open(ROOT / "phase3_labels/labels.csv", encoding="utf-8")) if r["video_url"] == CLIP.name)
    bd.FIGHT_ID = row["fight_id"]
    A = bd.analyse(CLIP, row["attacker"])          # cached: data/mvp/pantoja_asakura_r2_b_blind.pkl
    S = bd.Show(CLIP, A)
    tmp = OUT.with_suffix(".tmp.mp4")
    S.writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), S.fps, (W, H))
    step = lambda title, sub: S.white([(title, "bold", INK)] + [(ln, "sub", MUTED) for ln in sub.split(chr(10))], 2.7 + 0.5 * sub.count(chr(10)))

    S.logo(2.0)
    S.white([("Can a computer read", "mid", INK), ("a rear-naked choke?", "mid", MUTED)], 2.5)
    # the plan -> the details are labels -> which details
    step("The plan", "Show a computer a UFC rear-naked choke.\nIt predicts the odds it finishes,\nhow long it takes, and which details matter.")
    step("The details are labels", "For every choke, we typed in by hand\nwhat a fan would notice.\nThe computer learns from these labels.")
    step("The setup", "Grip: figure-four, palm-to-palm, wrist pull\nArm: under the chin or over the jaw\nBack: body triangle or two hooks")
    step("The fight for the neck", "Two-on-one on the choking arm\nChoking hand hidden · chin tucked\nDefender flattened out")
    step("Start and finish", "Start: back mount, turtle, standing, scramble\nEnd: tap, ref stop, out cold, escape, bell\nCan a computer see all this from video?")
    # first idea: skeletons
    step("First idea: skeletons", "A pose model marks 17 joints per fighter,\nturning each body into a stick figure.")
    last = skeleton_stills(S, STILLS, 0.9, None)
    still_freeze(S, last, "Whose arm is whose?", "In a choke, the two bodies are so tangled\nthe model can't tell whose joints are whose.", 3.6)
    S.white([("4 of 48", "bold", INK), ("frames where it got both fighters right", "sub", MUTED), ("So we dropped skeletons.", "sub", MUTED)], 3.2)
    # next idea: raw pixels
    step("Next idea: raw pixels", "No skeletons. An image model reads\neach choke's first seconds as numbers.\nA simple model then guesses odds and time.")
    S.white([("No better than a guess", "name", INK), ("0.256  vs  0.257", "bold", INK), ("Odds: video vs guessing the average each time", "sub", MUTED),
             ("3.3 s  vs  3.4 s", "bold", INK), ("Time: typical miss, video vs the usual time", "sub", MUTED),
             ("Brier score: odds error, lower = better", "sub", AMBER)], 5.0)
    step("The lesson", "Asking video for everything at once failed.\nNow: break it into smaller pieces\nand test each piece on its own.")
    # where it stands: the finish model
    step("Where it stands now", "One piece already works: the finish model.\nIt turns the typed details into\ntwo things on screen.")
    step("Finish %", "The odds this choke ends the fight,\nupdated as the details change.")
    step("Defender's HP bar", "How much fight the defender has left.\nIt drains as the choke gets tighter.")
    insert_clip(S, HUD_CLIP, 23.5, 40.0, row, "Hand-typed")
    S.white([("Pantoja vs Asakura", "name", INK), ("30% → 92%", "bold", INK), ("finish odds when the figure-four locks in", "sub", MUTED)], 3.2)
    step("The catch", "The computer can't yet read these\ndetails from video. Today they're typed in.\nThe finish math works. Proof comes next.")
    S.white([("Next:", "bold", MUTED), ("testing the conclusions.", "name", INK)], 3.6)

    S.writer.release()
    ff = shutil.which("ffmpeg")
    if not ff:
        cand = sorted(Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/**/ffmpeg.exe"))
        ff = str(cand[0]) if cand else None
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(OUT)], check=True)
        tmp.unlink()
    else:
        tmp.replace(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    render()
