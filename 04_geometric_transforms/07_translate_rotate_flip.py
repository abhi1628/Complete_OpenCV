"""Translation, rotation (with and without cropping) and flipping using 2x3 affine matrices."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = cv2.resize(load("originals/mjolnir.jpg"), (400, 400), interpolation=cv2.INTER_AREA)
h, w = img.shape[:2]

# Translation matrix [[1, 0, tx], [0, 1, ty]]
M_t = np.float32([[1, 0, 60], [0, 1, 40]])
shifted = cv2.warpAffine(img, M_t, (w, h))

# Rotation about the centre: getRotationMatrix2D(center, angle_degrees_ccw, scale)
M_r = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
rotated = cv2.warpAffine(img, M_r, (w, h))  # corners get cut off


def rotate_bound(image, angle):
    """Rotate without cropping by enlarging the output canvas."""
    (hh, ww) = image.shape[:2]
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(hh * sin + ww * cos), int(hh * cos + ww * sin)
    M[0, 2] += nw / 2 - ww / 2
    M[1, 2] += nh / 2 - hh / 2
    return cv2.warpAffine(image, M, (nw, nh), borderValue=(255, 255, 255))


full = rotate_bound(img, 30)
rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)   # exact, lossless 90-degree steps
flip_h = cv2.flip(img, 1)   # 1 = horizontal (mirror), 0 = vertical, -1 = both
flip_v = cv2.flip(img, 0)
print("rotation matrix:\n", M_r.round(3))

show("Translate rotate flip", grid([img, shifted, rotated, full, rot90, flip_h, flip_v],
                                   ["original", "translate (60, 40)", "rotate 30 (cropped)", "rotate 30 (bound)",
                                    "ROTATE_90_CLOCKWISE", "flip horizontal", "flip vertical"], cols=4, cell_width=240))
wait(0)
close()
