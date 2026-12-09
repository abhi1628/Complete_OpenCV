"""Classify shapes by approximating contours with fewer vertices (Douglas-Peucker, approxPolyDP)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, show, wait

# draw a test canvas of known shapes
canvas = np.full((400, 700, 3), 255, np.uint8)
cv2.rectangle(canvas, (40, 40), (160, 160), (200, 80, 0), -1)                         # square
cv2.rectangle(canvas, (200, 60), (400, 140), (0, 150, 0), -1)                         # rectangle
cv2.circle(canvas, (520, 100), 70, (0, 0, 200), -1)                                   # circle
cv2.fillPoly(canvas, [np.array([[80, 360], [160, 220], [240, 360]])], (120, 0, 160))   # triangle
hexagon = np.array([[340 + 70 * np.cos(a), 290 + 70 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 7)[:-1]])
cv2.fillPoly(canvas, [hexagon.astype(np.int32)], (0, 140, 200))                        # hexagon
pentagon = np.array([[560 + 70 * np.cos(a - np.pi / 2), 300 + 70 * np.sin(a - np.pi / 2)]
                     for a in np.linspace(0, 2 * np.pi, 6)[:-1]])
cv2.fillPoly(canvas, [pentagon.astype(np.int32)], (90, 90, 90))                         # pentagon

gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


def classify(c):
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)   # epsilon = 2% of the perimeter
    v = len(approx)
    if v == 3:
        return "triangle", approx
    if v == 4:
        x, y, w, h = cv2.boundingRect(approx)
        return ("square" if 0.9 <= w / h <= 1.1 else "rectangle"), approx
    if v == 5:
        return "pentagon", approx
    if v == 6:
        return "hexagon", approx
    circularity = 4 * np.pi * cv2.contourArea(c) / peri ** 2
    return ("circle" if circularity > 0.85 else f"{v}-gon"), approx


for c in contours:
    name, approx = classify(c)
    M = cv2.moments(c)
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    cv2.drawContours(canvas, [approx], -1, (0, 0, 0), 2)
    cv2.putText(canvas, name, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    print(f"{name:10s} vertices={len(approx)}")

show("Shapes", canvas)
wait(0)
close()
