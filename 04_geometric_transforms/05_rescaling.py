"""Three ways to call cv2.resize: scale factors, absolute size, and interpolation choice.

Original: rescaling.py
Fixes: Windows path; h and w were computed but never shown; "cv2. imshow" typo-style spacing and a
trailing comma in the call; fixed size (780, 540) ignores the aspect ratio and INTER_NEAREST was
used for downscaling - all results are now shown side by side and the comments explain the trade-offs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

# read the image
im = load("originals/groot.jpg")
print("original:", im.shape)

# 1) relative: dsize=(0, 0) and scale factors fx, fy
h = cv2.resize(im, (0, 0), fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
# 2) absolute size (width, height) - may distort the aspect ratio
w = cv2.resize(im, (850, 800), interpolation=cv2.INTER_AREA)
# 3) absolute size with nearest-neighbour: fastest, but jagged
resized_image = cv2.resize(im, (780, 540), interpolation=cv2.INTER_NEAREST)
for name, x in [("fx=fy=0.1", h), ("850x800", w), ("780x540 nearest", resized_image)]:
    print(f"{name:16s} -> {x.shape}")

show("Resized Image", grid([h, w, resized_image], ["fx=fy=0.1", "(850, 800) distorted", "(780, 540) NEAREST"],
                           cols=3, cell_width=320))
wait(0)
close()
