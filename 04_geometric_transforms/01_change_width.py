"""Resize only the width (height kept) - this changes the aspect ratio.

Original: change_width.py
Fixes: Windows path; added a version that keeps the aspect ratio, since a fixed width with the
original height stretches the image.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("originals/lenna.jpg", cv2.IMREAD_UNCHANGED)
print("Original Dimensions : ", img.shape)

width = 440  # set the width pixel
height = img.shape[0]
dim = (width, height)  # (width, height)!

# resize image (enlarging -> INTER_CUBIC or INTER_LINEAR give smoother results than INTER_AREA)
resized = cv2.resize(img, dim, interpolation=cv2.INTER_CUBIC)
print("Resized Dimensions : ", resized.shape)

# keep the aspect ratio: scale the height by the same factor
r = width / img.shape[1]
keep = cv2.resize(img, (width, round(img.shape[0] * r)), interpolation=cv2.INTER_CUBIC)
print("Aspect-preserving   : ", keep.shape)

show("Resized image", grid([img, resized, keep], ["original", "width=440 (stretched)", "width=440 keep ratio"],
                           cols=3, cell_width=300))
wait(0)
close()
