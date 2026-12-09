"""Inspect the alpha (transparency) channel of a PNG.

Original: check_transparency.py
Fixes: peacock.png was not in the repo and the path was a Windows path; img[850][600]
was out of range for most images - the pixel is now picked relative to the image size;
added an explanation of the 4th channel and an alpha-composite demo.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("opencv-logo.png", cv2.IMREAD_UNCHANGED)  # keep the alpha channel
print("shape:", img.shape)  # (h, w, 4) -> B, G, R, A

h, w = img.shape[:2]
print("corner pixel  (B,G,R,A):", img[0, 0])            # transparent background -> A == 0
print("centre pixel  (B,G,R,A):", img[h // 2, w // 2])

if img.shape[2] == 4:
    alpha = img[:, :, 3]
    print(f"transparent pixels: {np.mean(alpha == 0):.1%}")

    # composite the logo over a coloured background using alpha as a weight
    fg = img[:, :, :3].astype(np.float32)
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    bg = np.full_like(fg, (60, 180, 75))
    composite = (a * fg + (1 - a) * bg).astype(np.uint8)
    show("Alpha channel and composite", grid([img[:, :, :3], alpha, composite],
                                             ["BGR (alpha dropped)", "alpha", "composited"]))
    wait(0)
else:
    print("No alpha channel in this image")
close()
