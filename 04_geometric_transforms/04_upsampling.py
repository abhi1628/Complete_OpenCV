"""Upsample (enlarge) an image by a percentage.

Original: upsampling.py
Fixes: Windows path; used INTER_AREA, which for enlarging behaves like nearest-neighbour and
gives blocky results - INTER_CUBIC is the right default for upscaling (INTER_LANCZOS4 for best
quality, INTER_LINEAR for speed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("originals/lenna.jpg", cv2.IMREAD_UNCHANGED)
print("Original Dimensions : ", img.shape)

scale_percent = 200  # percent of original size
width = int(img.shape[1] * scale_percent / 100)
height = int(img.shape[0] * scale_percent / 100)
dim = (width, height)

# resize image
resized = cv2.resize(img, dim, interpolation=cv2.INTER_CUBIC)
print("Resized Dimensions : ", resized.shape)

area = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
eye = (slice(230, 330), slice(230, 330))  # zoom on a detail
show("Resized image", grid([resized, resized[eye], area[eye]],
                           ["INTER_CUBIC 200%", "CUBIC zoom", "AREA zoom (blocky)"], cols=3, cell_width=300))
wait(0)
close()
