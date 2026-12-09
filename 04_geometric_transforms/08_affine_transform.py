"""Affine transforms: three point pairs define a 2x3 matrix (parallel lines stay parallel)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("building.jpg")
h, w = img.shape[:2]

src = np.float32([[50, 50], [w - 50, 50], [50, h - 50]])
dst = np.float32([[10, 100], [w - 90, 30], [80, h - 20]])
M = cv2.getAffineTransform(src, dst)
warped = cv2.warpAffine(img, M, (w, h))

# shear: x' = x + k*y
k = 0.3
S = np.float32([[1, k, 0], [0, 1, 0]])
sheared = cv2.warpAffine(img, S, (int(w + k * h), h))

# invert a transform to undo it
M_inv = cv2.invertAffineTransform(M)
restored = cv2.warpAffine(warped, M_inv, (w, h))

marked = img.copy()
for p, q in zip(src.astype(int), dst.astype(int)):
    cv2.circle(marked, tuple(int(v) for v in p), 6, (0, 0, 255), -1)
    cv2.circle(warped, tuple(int(v) for v in q), 6, (0, 255, 0), -1)
print("affine matrix:\n", M.round(3))
show("Affine", grid([marked, warped, sheared, restored], ["source points", "warped", "shear k=0.3", "inverse applied"],
                    cols=2, cell_width=380))
wait(0)
close()
