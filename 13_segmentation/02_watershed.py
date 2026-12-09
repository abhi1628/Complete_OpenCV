"""Separate touching objects with distance transform + markers + watershed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, show, wait

# synthetic "coins": overlapping discs that thresholding alone merges into one blob
rng = np.random.default_rng(7)
img = np.full((360, 480, 3), 200, np.uint8)
centres = [(110, 110), (175, 125), (240, 100), (300, 200), (360, 230), (150, 260), (215, 255), (400, 110)]
for cx, cy in centres:
    r = int(rng.integers(42, 52))
    cv2.circle(img, (cx, cy), r, (40, 90, 160), -1)
    cv2.circle(img, (cx, cy), r - 8, (60, 120, 190), 2)
img = cv2.GaussianBlur(img, (3, 3), 0)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

sure_bg = cv2.dilate(opening, kernel, iterations=3)                 # certainly background outside this
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)               # distance to nearest background pixel
# coin centres = local maxima of the distance map (a global threshold misses smaller coins)
local_max = cv2.dilate(dist, np.ones((31, 31), np.uint8))
peaks = ((dist == local_max) & (dist > 0.4 * dist.max())).astype(np.uint8) * 255
sure_fg = cv2.dilate(peaks, np.ones((9, 9), np.uint8))
unknown = cv2.subtract(sure_bg, sure_fg)

n, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1          # background = 1, coins = 2..n
markers[unknown == 255] = 0    # 0 = let watershed decide
markers = cv2.watershed(img, markers)  # boundaries become -1

out = img.copy()
out[markers == -1] = (0, 0, 255)
count = len(np.unique(markers)) - 2  # minus background(1) and boundary(-1)
n_blobs = cv2.connectedComponents(opening)[0] - 1
print(f"threshold alone finds {n_blobs} blob(s); watershed separates {count} coins (truth: {len(centres)})")
coloured = np.zeros_like(img)
for lab in range(2, markers.max() + 1):
    coloured[markers == lab] = rng.integers(60, 255, 3)
show("Watershed", grid([img, opening, dist, sure_fg, coloured, out],
                       ["input", "threshold + opening", "distance transform", "sure foreground",
                        "watershed regions", f"boundaries ({count} coins)"], cols=3, cell_width=300))
wait(0)
close()
