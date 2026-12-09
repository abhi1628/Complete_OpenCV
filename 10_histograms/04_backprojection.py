"""Histogram back-projection: find pixels that look like a sample patch (used by CamShift tracking)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("messi5.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# sample of grass (the "model") - in practice the user selects this region
roi = hsv[300:340, 0:120]
roi_hist = cv2.calcHist([roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

back = cv2.calcBackProject([hsv], [0, 1], roi_hist, [0, 180, 0, 256], 1)
disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
back = cv2.filter2D(back, -1, disc)  # smooth the per-pixel probabilities
_, mask = cv2.threshold(back, 50, 255, cv2.THRESH_BINARY)
result = cv2.bitwise_and(img, img, mask=mask)
print(f"pixels classified as grass: {cv2.countNonZero(mask) / mask.size:.1%}")

marked = img.copy()
cv2.rectangle(marked, (0, 300), (120, 340), (0, 0, 255), 2)
show("Back projection", grid([marked, back, result], ["model patch", "back projection", "grass mask applied"],
                             cols=3, cell_width=300))
wait(0)
close()
