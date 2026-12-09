"""Background subtraction with MOG2 and KNN: model the static scene, flag pixels that do not fit it.

Usage: python 02_background_subtraction.py [camera index | video path]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, max_frames, open_video, show_frame, wait

cap = open_video(sys.argv[1] if len(sys.argv) > 1 else None)
# history: frames used to learn the background; varThreshold: Mahalanobis distance for "foreground"
mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
knn = cv2.createBackgroundSubtractorKNN(history=300, dist2Threshold=400, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

limit, i = max_frames(300), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    m1 = mog2.apply(frame)          # 255 = foreground, 127 = shadow, 0 = background
    m2 = knn.apply(frame)
    fg = cv2.threshold(m1, 200, 255, cv2.THRESH_BINARY)[1]   # drop shadows
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    people = cv2.bitwise_and(frame, frame, mask=fg)
    show_frame("background subtraction",
               grid([frame, m1, m2, mog2.getBackgroundImage(), fg, people],
                    ["frame", "MOG2 (gray = shadow)", "KNN", "learned background", "MOG2 cleaned", "foreground"],
                    cols=3, cell_width=300), i, save_every=100)
    if wait(1) == ord("q") or (limit and i >= limit):
        break
cap.release()
close()
print(f"processed {i} frames")
