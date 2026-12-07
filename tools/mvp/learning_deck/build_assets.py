r"""Builds the LOCAL assets of the learning-process deck (tools/mvp/learning_deck/index.html) into data/mvp/learning_deck/.

    "%USERPROFILE%\.venvs\ufc-cv\Scripts\python.exe" -I tools/mvp/learning_deck/build_assets.py

Writes: skeleton stills (rncv_pose_v1 on the archived pose-review frames, data/pose_review/frames), an 18 s cut of the
Pantoja-Asakura finish-model demo (data/mvp/pantoja_v07c_demo.mp4), the logo, and a copy of index.html. Open
data/mvp/learning_deck/index.html in a browser. LOCAL ONLY: UFC frames and a clip; data/ is git-ignored, never upload.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("src", "tools", "tools/mvp")]
import blind_demo as bd  # noqa: E402
from yolo_pose_onnx import YoloPoseOnnx  # noqa: E402

OUT = ROOT / "data/mvp/learning_deck"
STILLS = ["r04_mid", "r03_mid", "r07_end", "r16_end"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = YoloPoseOnnx(ROOT / "models/rncv_pose_v1.onnx")
    for n in STILLS:
        fr = cv2.imread(str(ROOT / "data/pose_review/frames" / f"{n}.jpg"))
        k, s = det(fr, nms_thr=0.65, score_thr=0.25)
        img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        d = ImageDraw.Draw(img, "RGBA")
        for j in range(len(k)):
            bd.skeleton(d, k[j], s[j], (bd.WHITE, bd.AMBER, (255, 140, 70))[j % 3])
        img.convert("RGB").resize((1280, int(1280 * img.height / img.width))).save(OUT / f"{n}.jpg", quality=88)
    ff = shutil.which("ffmpeg") or str(sorted(Path.home().glob("AppData/Local/Microsoft/WinGet/Packages/**/ffmpeg.exe"))[0])
    subprocess.run([ff, "-v", "error", "-y", "-ss", "22.5", "-to", "40.5", "-i", str(ROOT / "data/mvp/pantoja_v07c_demo.mp4"), "-an",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "pantoja_finish.mp4")], check=True)
    shutil.copy(ROOT / "tools/mvp/assets/rncv_lockup.png", OUT)
    shutil.copy(Path(__file__).with_name("index.html"), OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
