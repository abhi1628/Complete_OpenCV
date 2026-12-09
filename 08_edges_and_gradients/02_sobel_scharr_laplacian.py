"""Image gradients: Sobel, Scharr and Laplacian; gradient magnitude and direction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

gray = load("building.jpg", cv2.IMREAD_GRAYSCALE)
gray = cv2.GaussianBlur(gray, (3, 3), 0)

# Use a float/16-bit depth: negative gradients would be clipped to 0 in uint8
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
scharr_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

clipped = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)  # the classic mistake: only + edges survive

# colour-code direction (hue) by magnitude (value)
hsv = np.zeros((*gray.shape, 3), np.uint8)
hsv[..., 0] = (angle / 2).astype(np.uint8)
hsv[..., 1] = 255
hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
direction = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

show("Gradients", grid([gray, np.abs(gx), np.abs(gy), clipped, magnitude, np.abs(scharr_x), np.abs(lap), direction],
                       ["input", "|Sobel x|", "|Sobel y|", "Sobel x in CV_8U (clipped)", "magnitude", "|Scharr x|",
                        "|Laplacian|", "direction (hue)"], cols=4, cell_width=240))
wait(0)
close()
