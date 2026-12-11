"""Build data/video/hands.mp4: a short clip of hand gestures for running the hand projects without a webcam.

Each still in data/hands/ is shown for 2 seconds with a slow zoom and drift so that the tracker
has to follow a moving hand, and the gestures change: fist, 1, 2, thumb up, open hands.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import DATA, video_writer

W, H, FPS, SECONDS = 640, 480, 15, 2
SEQUENCE = ["fist", "pointing_up", "victory", "thumb_up", "right_hands", "left_hands"]


def main():
    out = DATA / "video" / "hands.mp4"
    tmp = out.with_suffix(".tmp.mp4")
    writer = video_writer(tmp, FPS, (W, H))
    for name in SEQUENCE:
        img = cv2.imread(str(DATA / "hands" / f"{name}.jpg"))
        base = min(W / img.shape[1], H / img.shape[0])
        n = FPS * SECONDS
        for k in range(n):
            t = k / (n - 1)
            zoom = base * (0.85 + 0.15 * t)
            M = np.float32([[zoom, 0, 0], [0, zoom, 0]])
            M[0, 2] = W / 2 - zoom * img.shape[1] / 2 + 30 * np.sin(2 * np.pi * t)
            M[1, 2] = H / 2 - zoom * img.shape[0] / 2 + 15 * np.cos(2 * np.pi * t)
            frame = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            writer.write(frame)
    writer.release()
    try:  # re-encode to H.264 when ffmpeg is installed (5-10x smaller than mp4v)
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "26",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
    except (OSError, subprocess.CalledProcessError):
        tmp.replace(out)
    print(f"wrote {out} ({len(SEQUENCE) * FPS * SECONDS} frames)")


if __name__ == "__main__":
    main()
