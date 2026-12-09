"""Sparse optical flow: track Shi-Tomasi corners with pyramidal Lucas-Kanade and draw their trails.

Usage: python 03_optical_flow_lucas_kanade.py [camera index | video path]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, max_frames, open_video, output_dir, show_frame, wait

cap = open_video(sys.argv[1] if len(sys.argv) > 1 else None)
feature_params = dict(maxCorners=200, qualityLevel=0.2, minDistance=7, blockSize=7)
lk_params = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
rng = np.random.default_rng(0)
colors = rng.integers(0, 255, (1000, 3)).tolist()

ok, old = cap.read()
old_gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
trails = np.zeros_like(old)
limit, i = max_frames(200), 0
frame = old
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None, **lk_params)
    good_new, good_old = p1[st == 1], p0[st == 1]   # st = 1 where the point was found
    for j, (n, o) in enumerate(zip(good_new, good_old)):
        a, b = n.ravel()
        c, d = o.ravel()
        if np.hypot(a - c, b - d) > 0.5:             # only draw points that moved
            cv2.line(trails, (int(a), int(b)), (int(c), int(d)), colors[j % 1000], 2)
            cv2.circle(frame, (int(a), int(b)), 3, colors[j % 1000], -1)
    out = cv2.add(frame, trails)
    show_frame("Lucas-Kanade tracks", out, i)
    old_gray = gray
    p0 = good_new.reshape(-1, 1, 2)
    if i % 30 == 0 or len(p0) < 20:   # re-detect so new objects get points
        p0 = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
    if wait(30) == ord("q") or (limit and i >= limit):
        break
cv2.imwrite(str(output_dir() / "final_tracks.png"), cv2.add(frame, trails))
cap.release()
close()
print(f"tracked {i} frames; final tracks saved")
