"""An OpenCV image is just a NumPy array: shape, dtype, size, BGR order, copies vs views."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("fruits.jpg")
h, w, c = img.shape
print(f"type={type(img).__name__} dtype={img.dtype} shape={img.shape}")
print(f"height={h} width={w} channels={c} total values={img.size} bytes={img.nbytes}")
print("pixel (row=100, col=200) in BGR:", img[100, 200])
print("min/max/mean per channel:", img.min(axis=(0, 1)), img.max(axis=(0, 1)), img.mean(axis=(0, 1)).round(1))

gray = load("fruits.jpg", cv2.IMREAD_GRAYSCALE)
print("grayscale shape:", gray.shape, "(no channel axis)")

# Slicing returns a VIEW: changing it changes the original
view = img[0:50, 0:50]
view[:] = (0, 0, 255)
print("after editing the view, img[0,0] =", img[0, 0])

# .copy() gives an independent array
safe = img.copy()
safe[60:110, 0:50] = (255, 0, 0)
print("original untouched at [60,0]:", img[60, 0], "copy:", safe[60, 0])

# Matplotlib/PIL expect RGB - showing BGR data as RGB swaps red and blue
as_rgb = img[:, :, ::-1]
show("Views, copies and channel order", grid([img, safe, as_rgb],
                                             ["img (view edited)", "copy edited", "BGR read as RGB"]))
print("float image range for maths:", img.astype(np.float32).max() / 255.0)
wait(0)
close()
