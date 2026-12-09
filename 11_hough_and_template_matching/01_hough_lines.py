"""Detect straight lines: standard Hough (rho, theta) and probabilistic Hough (segments)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("sudoku.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

standard = img.copy()
lines = cv2.HoughLines(edges, rho=1, theta=np.pi / 180, threshold=200)
# reshape: OpenCV 4 returns (N, 1, 2) / (N, 1, 4), OpenCV 5 may return (N, 2) / (N, 4)
for rho, theta in (lines.reshape(-1, 2) if lines is not None else []):
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    p1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * a))
    p2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * a))
    cv2.line(standard, p1, p2, (0, 0, 255), 1)

prob = img.copy()
segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=100, maxLineGap=10)
for x1, y1, x2, y2 in (segments.reshape(-1, 4) if segments is not None else []):
    cv2.line(prob, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
print(f"HoughLines: {0 if lines is None else len(lines)} lines, HoughLinesP: "
      f"{0 if segments is None else len(segments)} segments")

show("Hough lines", grid([edges, standard, prob], ["Canny", "HoughLines (infinite lines)", "HoughLinesP (segments)"],
                         cols=3, cell_width=320))
wait(0)
close()
