"""Perspective (homography) warp: four point pairs -> 3x3 matrix. Classic 'bird's eye' sudoku fix."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("sudoku.png")

# Corners of the puzzle in the photo (TL, TR, BR, BL); see projects/document_scanner for automatic detection
src = np.float32([[73, 84], [492, 69], [520, 522], [34, 516]])
side = 450
dst = np.float32([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]])

H = cv2.getPerspectiveTransform(src, dst)
flat = cv2.warpPerspective(img, H, (side, side))

# project a point through the homography
pt = np.float32([[[290, 290]]])
print("point (290, 290) maps to", cv2.perspectiveTransform(pt, H).ravel().round(1))
print("homography:\n", H.round(4))

marked = img.copy()
cv2.polylines(marked, [src.astype(np.int32)], True, (0, 0, 255), 3)
show("Perspective", grid([marked, flat], ["corners", "warped top-down"], cols=2, cell_width=420))
wait(0)
close()
