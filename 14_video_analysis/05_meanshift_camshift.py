"""Colour-histogram tracking with MeanShift (fixed window) and CamShift (adapts size and rotation).

By default the script renders a short synthetic clip - an orange ball that moves, grows and shrinks
over a busy background - so you can see CamShift resize its window while MeanShift cannot.
Pass a video and an initial box to track something real:
    python 05_meanshift_camshift.py my_video.mp4 x y w h
Hue tracking needs a colourful target; on gray, low-saturation scenes the window drifts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, max_frames, output_dir, show_frame, wait


def synthetic_frames(n=180):
    bg = cv2.resize(load("starry_night.jpg"), (640, 480))
    bg = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)  # gray backdrop
    for t in range(n):
        f = bg.copy()
        cx = int(320 + 220 * np.sin(t / 25))
        cy = int(240 + 120 * np.sin(t / 17))
        r = int(30 + 25 * (1 + np.sin(t / 30)))             # radius changes over time
        cv2.circle(f, (cx, cy), r, (0, 140, 255), -1)
        cv2.circle(f, (cx - r // 3, cy - r // 3), max(2, r // 5), (180, 220, 255), -1)  # highlight
        yield f


if len(sys.argv) >= 6:
    cap = cv2.VideoCapture(sys.argv[1])
    frames = iter(lambda: cap.read()[1], None)
    track_window = tuple(int(v) for v in sys.argv[2:6])
else:
    frames = synthetic_frames()
    track_window = (320 - 30, 240 - 30, 60, 60)  # around the ball in frame 0

frame = next(frames)
x, y, w, h = track_window
hsv_roi = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv_roi, (0, 60, 32), (180, 255, 255))  # ignore dark / unsaturated pixels
roi_hist = cv2.calcHist([hsv_roi], [0], mask, [180], [0, 180])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
ms_window, cs_window = track_window, track_window
limit, i = max_frames(), 0
for frame in frames:
    i += 1
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    prob = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)  # per-pixel "looks like the target"
    _, ms_window = cv2.meanShift(prob, ms_window, term)          # climbs to the densest window
    rot_rect, cs_window = cv2.CamShift(prob, cs_window, term)    # + re-estimates size and angle
    mx, my, mw, mh = ms_window
    cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (255, 0, 0), 2)
    cv2.polylines(frame, [cv2.boxPoints(rot_rect).astype(np.int32)], True, (0, 255, 0), 2)
    cv2.putText(frame, "MeanShift (blue)  CamShift (green)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    show_frame("meanshift camshift", frame, i, save_every=60)
    if wait(30) == ord("q") or (limit and i >= limit):
        break
cv2.imwrite(str(output_dir() / "last_frame.png"), frame)
close()
print(f"tracked {i} frames; CamShift window now {cs_window}, MeanShift window still {ms_window[2:]} in size")
