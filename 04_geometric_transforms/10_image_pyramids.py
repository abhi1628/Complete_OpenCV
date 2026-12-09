"""Gaussian and Laplacian pyramids, and pyramid blending of an apple and an orange."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

A = cv2.resize(load("apple.jpg"), (512, 512))
B = cv2.resize(load("orange.jpg"), (512, 512))
levels = 6

# Gaussian pyramid: blur + drop every other row/col
gA, gB = [A.astype(np.float32)], [B.astype(np.float32)]
for _ in range(levels):
    gA.append(cv2.pyrDown(gA[-1]))
    gB.append(cv2.pyrDown(gB[-1]))


def laplacian(gauss):
    """Each level = Gaussian level - upsampled next level (the detail lost by pyrDown)."""
    lap = [gauss[-1]]
    for i in range(len(gauss) - 1, 0, -1):
        up = cv2.pyrUp(gauss[i], dstsize=(gauss[i - 1].shape[1], gauss[i - 1].shape[0]))
        lap.append(gauss[i - 1] - up)
    return lap


lA, lB = laplacian(gA), laplacian(gB)
# join left half of A with right half of B at every level, then collapse the pyramid
joined = [np.hstack((a[:, : a.shape[1] // 2], b[:, a.shape[1] // 2:])) for a, b in zip(lA, lB)]
blend = joined[0]
for lev in joined[1:]:
    blend = cv2.pyrUp(blend, dstsize=(lev.shape[1], lev.shape[0])) + lev
blend = np.clip(blend, 0, 255).astype(np.uint8)
direct = np.hstack((A[:, :256], B[:, 256:]))

print("pyramid sizes:", [g.shape[:2] for g in gA])
lap_vis = [np.clip(np.abs(lv) * 4, 0, 255).astype(np.uint8) for lv in lA[-4:-1]]
show("Pyramids", grid([A, gA[2].astype(np.uint8), *lap_vis, direct, blend],
                      ["apple", "pyrDown x2", "Laplacian L2", "Laplacian L1", "Laplacian L0", "direct join",
                       "pyramid blend"],
                      cols=4, cell_width=240))
wait(0)
close()
