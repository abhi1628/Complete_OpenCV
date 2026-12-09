"""Detect circles with the Hough gradient method and count them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, show, wait

img = load("smarties.png")
gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)

# dp: accumulator resolution, minDist between centres, param1: Canny high threshold, param2: accumulator threshold
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=100, param2=30,
                           minRadius=15, maxRadius=50)
out = img.copy()
if circles is not None:
    circles = np.round(circles.reshape(-1, 3)).astype(int)
    for x, y, r in circles:
        cv2.circle(out, (x, y), r, (0, 255, 0), 2)
        cv2.circle(out, (x, y), 2, (0, 0, 255), 3)
    print(f"found {len(circles)} circles; radii {circles[:, 2].min()}-{circles[:, 2].max()} px")
    cv2.putText(out, f"{len(circles)} circles", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
else:
    print("no circles found")
show("Hough circles", out)
wait(0)
close()
