"""Principal Component Analysis with cv2.PCACompute2: find each object's orientation from its pixels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, show, wait

img = load("pca_test1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, bw = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

for c in contours:
    area = cv2.contourArea(c)
    if not 1e2 < area < 1e5:
        continue
    pts = c.reshape(-1, 2).astype(np.float64)
    mean, eigvec, eigval = cv2.PCACompute2(pts, mean=np.empty(0))
    cx, cy = mean[0]
    angle = np.degrees(np.arctan2(eigvec[0, 1], eigvec[0, 0]))
    for v, e, col in ((eigvec[0], eigval[0, 0], (0, 255, 0)), (eigvec[1], eigval[1, 0], (255, 255, 0))):
        length = 2 * np.sqrt(e)  # 2 standard deviations along this axis
        tip = (int(cx + v[0] * length), int(cy + v[1] * length))
        cv2.arrowedLine(img, (int(cx), int(cy)), tip, col, 2, tipLength=0.2)
    cv2.drawContours(img, [c], 0, (0, 0, 255), 2)
    cv2.putText(img, f"{angle:.0f} deg", (int(cx) + 10, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    ratio = eigval[0, 0] / eigval[1, 0]
    print(f"object at ({cx:.0f}, {cy:.0f}): main axis {angle:6.1f} deg, eigenvalue ratio {ratio:.1f}")
show("PCA orientation", img)
wait(0)
close()
