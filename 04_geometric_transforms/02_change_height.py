"""Resize only the height (width kept).

Original: change_height.py
Fixes: Windows path; INTER_AREA is meant for shrinking - for enlarging 256 -> 440 rows INTER_CUBIC
is used; added an aspect-preserving helper.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait


def resize_keep_aspect(image, width=None, height=None, inter=cv2.INTER_AREA):
    """Resize to a given width OR height, keeping the aspect ratio."""
    h, w = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / h
        dim = (round(w * r), height)
    else:
        r = width / w
        dim = (width, round(h * r))
    return cv2.resize(image, dim, interpolation=inter)


img = load("originals/lenna.jpg", cv2.IMREAD_UNCHANGED)
print("Original Dimensions : ", img.shape)

width = img.shape[1]
height = 440  # set height pixels
dim = (width, height)

# resize image
resized = cv2.resize(img, dim, interpolation=cv2.INTER_CUBIC)
print("Resized Dimensions : ", resized.shape)

keep = resize_keep_aspect(img, height=440, inter=cv2.INTER_CUBIC)
print("Aspect-preserving   : ", keep.shape)

show("Resized image", grid([img, resized, keep], ["original", "height=440 (stretched)", "height=440 keep ratio"],
                           cols=3, cell_width=300))
wait(0)
close()
