"""Segment objects by colour with an HSV range (cv2.inRange) - more robust to lighting than BGR."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("smarties.png")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Hue ranges for 8-bit HSV (0..179). Red wraps around 0, so it needs two ranges.
ranges = {
    "red": [((0, 150, 70), (5, 255, 255)), ((170, 150, 70), (179, 255, 255))],
    "orange": [((7, 150, 120), (20, 255, 255))],
    "green": [((40, 80, 60), (85, 255, 255))],
    "blue": [((95, 120, 60), (130, 255, 255))],
}
tiles, titles = [img], ["original"]
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
for name, parts in ranges.items():
    mask = np.zeros(img.shape[:2], np.uint8)
    for lo, hi in parts:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # remove speckles
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    count = int(np.sum(stats[1:, cv2.CC_STAT_AREA] > 300))
    print(f"{name:6s}: {count} blobs")
    tiles.append(cv2.bitwise_and(img, img, mask=mask))
    titles.append(f"{name} ({count})")
show("HSV colour segmentation", grid(tiles, titles, cols=5, cell_width=260))
wait(0)
close()
