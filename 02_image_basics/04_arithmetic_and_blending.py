"""Image arithmetic: saturating cv2.add vs wrapping NumPy +, brightness/contrast, blending."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

# Use 2-D arrays: OpenCV 5 treats a 1-D array of up to 4 numbers as a scalar, not an image.
x = np.full((1, 1), 250, np.uint8)
y = np.full((1, 1), 10, np.uint8)
print("cv2.add(250, 10) =", cv2.add(x, y)[0, 0], "(saturates at 255)")
print("numpy 250 + 10   =", (x + y)[0, 0], "(wraps around modulo 256)")

img = load("starry_night.jpg")
img = cv2.resize(img, (480, 380))

brighter = cv2.add(img, np.full_like(img, 60))
darker = cv2.subtract(img, np.full_like(img, 60))
# new = alpha * img + beta (contrast, brightness) with saturation
contrast = cv2.convertScaleAbs(img, alpha=1.6, beta=-40)

# gamma correction via a lookup table: out = 255 * (in/255) ** gamma
gamma = 0.5
lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], np.uint8)
gamma_img = cv2.LUT(img, lut)

# blending two images: dst = a*img1 + b*img2 + g
other = cv2.resize(load("butterfly.jpg"), (480, 380))
blend = cv2.addWeighted(img, 0.6, other, 0.4, 0)

show("Arithmetic", grid([img, brighter, darker, contrast, gamma_img, blend],
                        ["original", "+60 (cv2.add)", "-60", "alpha 1.6 beta -40", "gamma 0.5", "addWeighted 0.6/0.4"]))
wait(0)
close()
