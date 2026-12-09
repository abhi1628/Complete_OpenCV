"""Compare interpolation methods when enlarging a small crop 6x, and time them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import cv2

from cv_helpers import close, grid, load, show, wait

crop = load("baboon.jpg")[200:260, 200:260]
methods = {
    "NEAREST": cv2.INTER_NEAREST,
    "LINEAR": cv2.INTER_LINEAR,
    "AREA": cv2.INTER_AREA,
    "CUBIC": cv2.INTER_CUBIC,
    "LANCZOS4": cv2.INTER_LANCZOS4,
    "NEAREST_EXACT": cv2.INTER_NEAREST_EXACT,
}
tiles, titles = [], []
big = load("baboon.jpg")
for name, flag in methods.items():
    tiles.append(cv2.resize(crop, None, fx=6, fy=6, interpolation=flag))
    t = time.perf_counter()
    for _ in range(20):
        cv2.resize(big, None, fx=2.5, fy=2.5, interpolation=flag)
    ms = (time.perf_counter() - t) / 20 * 1000
    titles.append(f"{name} {ms:.1f} ms")
    print(f"{name:14s} {ms:6.2f} ms per 2.5x upscale of {big.shape[1]}x{big.shape[0]}")
show("Interpolation", grid(tiles, titles, cols=3, cell_width=300))
wait(0)
close()
