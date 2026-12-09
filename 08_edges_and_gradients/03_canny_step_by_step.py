"""Canny's four stages re-implemented with NumPy: blur, gradient, non-maximum suppression, hysteresis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

gray = load("originals/lenna.jpg", cv2.IMREAD_GRAYSCALE)

# 1. smooth
blur = cv2.GaussianBlur(gray, (5, 5), 1.4).astype(np.float32)
blur_u8 = blur.astype(np.uint8)
# 2. gradient magnitude and direction
gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
mag = np.hypot(gx, gy)
ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180

# 3. non-maximum suppression: keep a pixel only if it is the max along the gradient direction
q = np.zeros_like(ang, np.int8)
q[(ang >= 22.5) & (ang < 67.5)] = 1
q[(ang >= 67.5) & (ang < 112.5)] = 2
q[(ang >= 112.5) & (ang < 157.5)] = 3
pad = np.pad(mag, 1)
H, W = mag.shape
# y grows downwards, so a 45-degree gradient points to the lower-right neighbour
neighbours = {0: ((0, 1), (0, -1)), 1: ((1, 1), (-1, -1)), 2: ((-1, 0), (1, 0)), 3: ((1, -1), (-1, 1))}
nms = np.zeros_like(mag)
for d, ((dy1, dx1), (dy2, dx2)) in neighbours.items():
    n1 = pad[1 + dy1:1 + dy1 + H, 1 + dx1:1 + dx1 + W]
    n2 = pad[1 + dy2:1 + dy2 + H, 1 + dx2:1 + dx2 + W]
    keep = (q == d) & (mag >= n1) & (mag >= n2)
    nms[keep] = mag[keep]

# 4. double threshold + hysteresis: weak edges survive only if connected to strong ones
high, low = 200.0, 100.0
strong = nms >= high
weak = (nms >= low) & ~strong
n, labels = cv2.connectedComponents((strong | weak).astype(np.uint8), connectivity=8)
strong_labels = np.unique(labels[strong])
edges = np.isin(labels, strong_labels[strong_labels > 0]).astype(np.uint8) * 255

ref = cv2.Canny(blur_u8, 100, 200, L2gradient=True)  # same pre-blur for a fair comparison
a, b = edges > 0, ref > 0
print(f"edge pixels: ours={a.sum()} cv2.Canny={b.sum()}  overlap IoU={np.sum(a & b) / np.sum(a | b):.2f}")
print("IoU close to 1.0 means the four stages above reproduce cv2.Canny")
show("Canny stages", grid([gray, mag, nms, (strong * 255).astype(np.uint8) + (weak * 90).astype(np.uint8), edges, ref],
                          ["input", "gradient magnitude", "non-max suppression", "strong (white) / weak (gray)",
                           "hysteresis (ours)", "cv2.Canny"], cols=3, cell_width=256))
wait(0)
close()
