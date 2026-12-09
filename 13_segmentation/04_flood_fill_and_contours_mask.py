"""Flood fill from a seed point (magic wand) and fill holes in a binary mask."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("fruits.jpg")
h, w = img.shape[:2]

# magic wand: fill pixels connected to the seed whose colour is within loDiff/upDiff
wand = img.copy()
mask = np.zeros((h + 2, w + 2), np.uint8)  # floodFill needs a mask 2 px larger
seed = (470, 170)  # on the lime
flags = 4 | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
area, *_ = cv2.floodFill(wand, mask, seed, (255, 0, 255), (30, 30, 30), (30, 30, 30), flags)
cv2.circle(wand, seed, 6, (0, 255, 0), -1)
print("pixels filled:", area)

# fill holes: flood the background from a corner, invert, OR with the original
ring = np.zeros((200, 200), np.uint8)
cv2.circle(ring, (100, 100), 70, 255, 12)
flood = ring.copy()
cv2.floodFill(flood, np.zeros((202, 202), np.uint8), (0, 0), 255)
filled = ring | cv2.bitwise_not(flood)
show("Flood fill", grid([img, wand, ring, filled], ["input", "magic-wand fill", "ring", "holes filled"],
                        cols=2, cell_width=320))
wait(0)
close()
