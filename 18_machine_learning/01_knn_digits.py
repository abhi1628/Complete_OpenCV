"""k-Nearest Neighbours on 5000 handwritten digits (20x20 px) with cv2.ml.KNearest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

digits = load("digits.png", cv2.IMREAD_GRAYSCALE)        # 50 rows x 100 cols of 20x20 digits
cells = np.array([np.hsplit(r, 100) for r in np.vsplit(digits, 50)])  # (50, 100, 20, 20)
labels = np.repeat(np.arange(10), 500)                     # each 5 rows = one digit class

X = cells.reshape(-1, 400).astype(np.float32)              # raw pixels as features
rng = np.random.default_rng(0)
idx = rng.permutation(len(X))
train, test = idx[:4000], idx[4000:]

knn = cv2.ml.KNearest_create()
knn.train(X[train], cv2.ml.ROW_SAMPLE, labels[train].astype(np.float32))
for k in (1, 3, 5, 7):
    _, result, _, _ = knn.findNearest(X[test], k=k)
    acc = np.mean(result.ravel() == labels[test])
    print(f"k={k}: accuracy {acc:.2%}")

_, result, _, _ = knn.findNearest(X[test], k=3)
wrong = test[result.ravel() != labels[test]][:12]
tiles = [cv2.resize(cells.reshape(-1, 20, 20)[i], (80, 80), interpolation=cv2.INTER_NEAREST) for i in wrong]
titles = [f"{labels[i]}->{int(result.ravel()[list(test).index(i)])}" for i in wrong]
print("confusion examples (true->pred):", titles)
show("kNN mistakes", grid(tiles, titles, cols=6, cell_width=110))
wait(0)
close()
