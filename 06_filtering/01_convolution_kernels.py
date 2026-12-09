"""2-D convolution with cv2.filter2D: box, sharpen, emboss, outline and motion-blur kernels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("building.jpg")
kernels = {
    "box 5x5": np.ones((5, 5), np.float32) / 25,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
    "emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32),
    "outline": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32),
    "motion blur": np.eye(9, dtype=np.float32) / 9,
}
tiles, titles = [img], ["original"]
for name, k in kernels.items():
    # ddepth=-1 keeps uint8 (results are saturated to 0..255)
    tiles.append(cv2.filter2D(img, -1, k))
    titles.append(name)
    print(f"{name:12s} sum={k.sum():.2f}  (sum 1 keeps brightness, sum 0 -> edges only)")

# unsharp mask: sharpened = img + amount * (img - blurred)
blurred = cv2.GaussianBlur(img, (0, 0), 3)
unsharp = cv2.addWeighted(img, 1.8, blurred, -0.8, 0)
tiles.append(unsharp)
titles.append("unsharp mask")
show("Kernels", grid(tiles, titles, cols=4, cell_width=260))
wait(0)
close()
