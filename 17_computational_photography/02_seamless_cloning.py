"""Poisson (seamless) cloning: paste an object so its colours blend with the destination."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

dst = cv2.resize(load("starry_night.jpg"), (640, 480))
src = load("apple.jpg")
src = cv2.resize(src, (220, 220))
mask = np.zeros(src.shape[:2], np.uint8)
cv2.circle(mask, (110, 118), 98, 255, -1)
center = (470, 330)

naive = dst.copy()
y0, x0 = center[1] - 110, center[0] - 110
roi = naive[y0:y0 + 220, x0:x0 + 220]
roi[mask > 0] = src[mask > 0]

normal = cv2.seamlessClone(src, dst, mask, center, cv2.NORMAL_CLONE)   # keeps source texture
mixed = cv2.seamlessClone(src, dst, mask, center, cv2.MIXED_CLONE)     # keeps the stronger gradient
# NORMAL keeps the apple but shifts its colours toward the painting (boundary colours must match);
# MIXED keeps whichever gradient is stronger, so the busy brush strokes win - good for text or logos.
show("Seamless cloning", grid([src, mask, naive, normal, mixed],
                              ["source", "mask", "copy-paste", "NORMAL_CLONE", "MIXED_CLONE"], cols=3, cell_width=300))
wait(0)
close()
