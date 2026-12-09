"""Label connected regions with statistics - a fast alternative to contours for counting blobs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("detect_blob.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)  # bright blobs on a black background

n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
print(f"{n - 1} components (label 0 is background)")

rng = np.random.default_rng(3)
colours = rng.integers(50, 255, (n, 3), dtype=np.uint8)
colours[0] = 0
coloured = colours[labels]
out = img.copy()
for i in range(1, n):
    x, y, w, h, area = stats[i]
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 1)
    cv2.putText(out, str(area), (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
areas = stats[1:, cv2.CC_STAT_AREA]
print("area min / median / max:", areas.min(), int(np.median(areas)), areas.max())
show("Connected components", grid([binary, coloured, out], ["binary", "labels", "stats"], cols=3, cell_width=300))
wait(0)
close()
