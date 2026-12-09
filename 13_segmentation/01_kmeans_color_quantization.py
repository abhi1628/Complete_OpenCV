"""K-means clustering on pixel colours: reduce an image to K colours (colour quantisation)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("originals/scrappers.jpg")
pixels = img.reshape(-1, 3).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

tiles, titles = [img], ["original"]
for k in (2, 4, 8, 16):
    compactness, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    quant = centers.astype(np.uint8)[labels.ravel()].reshape(img.shape)
    tiles.append(quant)
    titles.append(f"K={k}")
    print(f"K={k:2d}  compactness (sum of squared distances) = {compactness:.3e}")

# palette strip for K=8
_, labels, centers = cv2.kmeans(pixels, 8, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
counts = np.bincount(labels.ravel(), minlength=8)
palette = np.zeros((60, 400, 3), np.uint8)
x = 0
for idx in np.argsort(-counts):
    w = int(round(400 * counts[idx] / counts.sum()))
    palette[:, x:x + w] = centers[idx]
    x += w
tiles.append(palette)
titles.append("K=8 palette by share")
show("K-means quantisation", grid(tiles, titles, cols=3, cell_width=300))
wait(0)
close()
