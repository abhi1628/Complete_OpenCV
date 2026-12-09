"""Compare images by their HSV histograms with four metrics - a tiny image-similarity search."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

names = ["apple.jpg", "orange.jpg", "fruits.jpg", "baboon.jpg", "board.jpg", "originals/groot_resized.jpg"]
images = {n: load(n) for n in names}


def hs_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])  # 2-D Hue x Saturation
    return cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)


query = "orange.jpg"
hq = hs_hist(images[query])
methods = {"Correlation (high=similar)": cv2.HISTCMP_CORREL, "Chi-square (low)": cv2.HISTCMP_CHISQR,
           "Intersection (high)": cv2.HISTCMP_INTERSECT, "Bhattacharyya (low)": cv2.HISTCMP_BHATTACHARYYA}
print(f"query = {query}")
print(f"{'image':28s}" + "".join(f"{m.split(' ')[0]:>15s}" for m in methods))
scores = {}
for n, img in images.items():
    h = hs_hist(img)
    vals = [cv2.compareHist(hq, h, m) for m in methods.values()]
    scores[n] = vals[3]
    print(f"{n:28s}" + "".join(f"{v:15.3f}" for v in vals))
ranked = sorted(scores, key=scores.get)
print("ranking by Bhattacharyya:", ranked)
show("Histogram similarity", grid([images[n] for n in ranked], [f"{i}. {n.split('/')[-1]} {scores[n]:.2f}"
                                                             for i, n in enumerate(ranked)], cols=3, cell_width=240))
wait(0)
close()
