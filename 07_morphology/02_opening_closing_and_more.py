"""Compound operations: opening, closing, gradient, top-hat, black-hat and structuring elements."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

rng = np.random.default_rng(1)
base = np.zeros((220, 320), np.uint8)
cv2.putText(base, "Open", (15, 140), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 14)
noisy = base.copy()
noisy[rng.random(base.shape) > 0.97] = 255           # white specks outside
holes = base.copy()
holes[(rng.random(base.shape) > 0.9) & (base > 0)] = 0  # black holes inside

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
opened = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, k)    # erode then dilate: removes small white noise
closed = cv2.morphologyEx(holes, cv2.MORPH_CLOSE, k)   # dilate then erode: fills small holes
gradient = cv2.morphologyEx(base, cv2.MORPH_GRADIENT, k)  # dilation - erosion = outline

# top-hat (img - opening) finds small bright details; black-hat (closing - img) small dark details
text = load("imageTextN.png", cv2.IMREAD_GRAYSCALE)
big = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
blackhat = cv2.morphologyEx(text, cv2.MORPH_BLACKHAT, big)

for name, shape in [("RECT", cv2.MORPH_RECT), ("ELLIPSE", cv2.MORPH_ELLIPSE), ("CROSS", cv2.MORPH_CROSS)]:
    print(name, "\n", cv2.getStructuringElement(shape, (5, 5)))

show("Morphology", grid([noisy, opened, holes, closed, gradient, text, blackhat],
                        ["noisy", "opening", "holes", "closing", "gradient", "text", "black-hat"],
                        cols=4, cell_width=260))
wait(0)
close()
