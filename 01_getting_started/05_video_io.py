"""Read frames from a webcam or video file and write a processed video.

Pass a camera index or a file path:  python 05_video_io.py 0   |   python 05_video_io.py my.mp4
Without a camera (or headless) the bundled sample video data/video/vtest.mp4 is used.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, max_frames, open_video, output_dir, show_frame, video_writer, wait

source = sys.argv[1] if len(sys.argv) > 1 else None
cap = open_video(source)

fps = cap.get(cv2.CAP_PROP_FPS) or 25
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 0 or -1 for live cameras
print(f"{width}x{height} @ {fps:.1f} fps, frames={total}")

out_path = output_dir() / "edges.mp4"
writer = video_writer(out_path, fps, (width, height))

limit = max_frames(150)
count = 0
while True:
    ok, frame = cap.read()  # ok is False at the end of the file or if the camera fails
    if not ok:
        break
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 80, 160)
    writer.write(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))  # writer expects 3-channel BGR of the declared size
    count += 1
    show_frame("video (q to quit)", frame, count)
    if wait(1) == ord("q") or (limit and count >= limit):
        break

cap.release()
writer.release()
close()
print(f"wrote {count} frames to {out_path}")
