"""Canny edge detection.

Original: edge.py
Fixes: Windows path to Images/lenna.jpg; both thresholds were 100 (Canny's hysteresis needs a
low and a high threshold, ratio about 1:2 or 1:3); no blur before Canny. Added an automatic
threshold choice based on the median intensity.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("originals/lenna.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

edges_original = cv2.Canny(img, 100, 100)  # what the original script did
edges = cv2.Canny(blurred, 100, 200)        # low, high thresholds


def auto_canny(image, sigma=0.33):
    """Pick thresholds around the median intensity."""
    v = float(np.median(image))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(image, lower, upper), (lower, upper)


auto, (lo, hi) = auto_canny(blurred)
print(f"auto thresholds: {lo}, {hi}")
print("edge pixels  original:", cv2.countNonZero(edges_original), " fixed:", cv2.countNonZero(edges),
      " auto:", cv2.countNonZero(auto))

show("Edge Detected Image", grid([img, edges_original, edges, auto],
                                 ["input", "Canny(100, 100) original", "blur + Canny(100, 200)", f"auto ({lo}, {hi})"],
                                 cols=4, cell_width=256))
wait(0)  # waits until a key is pressed
close()
