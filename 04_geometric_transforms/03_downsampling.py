"""Downsample (shrink) an image by a percentage.

Original: downsampling.py
Fixes: Windows path; added a comparison showing why INTER_AREA is preferred for shrinking
(INTER_NEAREST aliases fine detail).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("originals/groot.jpg", cv2.IMREAD_UNCHANGED)
print("Original Dimensions : ", img.shape)

scale_percent = 20  # percent of original size
width = int(img.shape[1] * scale_percent / 100)
height = int(img.shape[0] * scale_percent / 100)
dim = (width, height)

# resize image
resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
print("Resized Dimensions : ", resized.shape)

nearest = cv2.resize(img, dim, interpolation=cv2.INTER_NEAREST)
crop = (slice(height // 3, height // 3 + 120), slice(width // 3, width // 3 + 160))
show("Resized image", grid([resized, nearest, resized[crop], nearest[crop]],
                           ["INTER_AREA 20%", "INTER_NEAREST 20%", "AREA zoom", "NEAREST zoom (aliasing)"],
                           cols=2, cell_width=360))
wait(0)
close()
