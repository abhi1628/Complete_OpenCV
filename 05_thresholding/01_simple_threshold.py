"""Global thresholding with a fixed value and the five threshold types."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, show, wait

# a horizontal gradient makes the effect of each type obvious
grad = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (120, 1))
types = {
    "BINARY": cv2.THRESH_BINARY,          # v > T ? maxval : 0
    "BINARY_INV": cv2.THRESH_BINARY_INV,  # v > T ? 0 : maxval
    "TRUNC": cv2.THRESH_TRUNC,            # v > T ? T : v
    "TOZERO": cv2.THRESH_TOZERO,          # v > T ? v : 0
    "TOZERO_INV": cv2.THRESH_TOZERO_INV,  # v > T ? 0 : v
}
tiles, titles = [grad], ["input gradient"]
for name, t in types.items():
    retval, out = cv2.threshold(grad, 127, 255, t)
    tiles.append(out)
    titles.append(f"{name} (T={retval:.0f})")
show("Threshold types", grid(tiles, titles, cols=2, cell_width=400))
wait(0)
close()
