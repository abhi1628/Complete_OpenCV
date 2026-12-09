"""Simplest motion detector: difference between consecutive frames, thresholded and cleaned up.

Usage: python 01_frame_differencing.py [camera index | video path]   (default: webcam, else sample video)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, max_frames, open_video, show_frame, wait

cap = open_video(sys.argv[1] if len(sys.argv) > 1 else None)
ok, prev = cap.read()
prev_gray = cv2.GaussianBlur(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), (21, 21), 0)
limit, i, motion_frames = max_frames(300), 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
    diff = cv2.absdiff(prev_gray, gray)
    _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    moving = [c for c in contours if cv2.contourArea(c) > 500]
    motion_frames += bool(moving)
    for c in moving:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    show_frame("frame differencing", grid([frame, diff, mask], ["motion", "|frame - prev|", "mask"], cols=3), i)
    prev_gray = gray
    if wait(1) == ord("q") or (limit and i >= limit):
        break
cap.release()
close()
print(f"{motion_frames}/{i} frames contained motion")
