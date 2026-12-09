"""Contour properties: area, perimeter, centroid (moments), bounding boxes, circles, ellipses, hull."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, show, wait

img = load("pic1.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
out = img.copy()

print(f"{'#':>2} {'area':>8} {'perim':>7} {'centroid':>12} {'aspect':>6} {'extent':>6} {'solidity':>8} {'circ':>5}")
for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)):
    area = cv2.contourArea(c)
    if area < 100:
        continue
    perim = cv2.arcLength(c, closed=True)
    M = cv2.moments(c)
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    x, y, w, h = cv2.boundingRect(c)                       # upright box
    rect = cv2.minAreaRect(c)                              # rotated box ((cx, cy), (w, h), angle)
    (ex, ey), radius = cv2.minEnclosingCircle(c)
    hull = cv2.convexHull(c)
    solidity = area / cv2.contourArea(hull)
    circularity = 4 * np.pi * area / perim ** 2            # 1.0 for a perfect circle
    print(f"{i:2d} {area:8.0f} {perim:7.1f} {str((cx, cy)):>12} {w / h:6.2f} {area / (w * h):6.2f} "
          f"{solidity:8.2f} {circularity:5.2f}")

    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
    cv2.drawContours(out, [cv2.boxPoints(rect).astype(np.int32)], 0, (255, 0, 0), 2)
    cv2.circle(out, (int(ex), int(ey)), int(radius), (0, 200, 255), 1)
    cv2.drawContours(out, [hull], 0, (255, 0, 255), 1)
    if len(c) >= 5:
        cv2.ellipse(out, cv2.fitEllipse(c), (0, 0, 255), 1)
    cv2.circle(out, (cx, cy), 4, (0, 0, 0), -1)
    cv2.putText(out, str(i), (cx + 6, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

show("Contour features", out)
wait(0)
close()
