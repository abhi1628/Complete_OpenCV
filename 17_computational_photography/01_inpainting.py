"""Inpainting: fill damaged or unwanted regions from their surroundings (Telea and Navier-Stokes)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("originals/lenna.jpg")
damaged = img.copy()
mask = np.zeros(img.shape[:2], np.uint8)
rng = np.random.default_rng(5)
for _ in range(14):  # scratches
    p1 = tuple(int(v) for v in rng.integers(0, 256, 2))
    p2 = tuple(int(v) for v in rng.integers(0, 256, 2))
    cv2.line(mask, p1, p2, 255, 3)
cv2.putText(mask, "2026", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)  # a "date stamp"
damaged[mask > 0] = (255, 255, 255)

telea = cv2.inpaint(damaged, mask, 5, cv2.INPAINT_TELEA)  # fast marching
ns = cv2.inpaint(damaged, mask, 5, cv2.INPAINT_NS)        # fluid dynamics
for name, out in (("damaged", damaged), ("Telea", telea), ("Navier-Stokes", ns)):
    print(f"{name:14s} PSNR vs original: {cv2.PSNR(img, out):.2f} dB")
show("Inpainting", grid([img, mask, damaged, telea, ns], ["original", "mask", "damaged", "INPAINT_TELEA",
                                                         "INPAINT_NS"], cols=3, cell_width=256))
wait(0)
close()
