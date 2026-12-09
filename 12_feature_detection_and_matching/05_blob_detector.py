"""SimpleBlobDetector: find blobs filtered by area, circularity, convexity and inertia."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, show, wait

img = load("detect_blob.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

params = cv2.SimpleBlobDetector_Params()
params.filterByColor = True
params.blobColor = 255          # bright blobs on dark background
params.filterByArea = True
params.minArea = 200
params.maxArea = 50000
params.filterByCircularity = True
params.minCircularity = 0.6     # 4*pi*area/perimeter^2
params.filterByConvexity = True
params.minConvexity = 0.8
params.filterByInertia = True
params.minInertiaRatio = 0.3    # 1 = circle, 0 = line
detector = cv2.SimpleBlobDetector_create(params)
kps = detector.detect(gray)
print(f"{len(kps)} round blobs:")
for k in kps:
    print(f"  centre=({k.pt[0]:.0f}, {k.pt[1]:.0f}) diameter={k.size:.1f}")
out = cv2.drawKeypoints(img, kps, np.array([]), (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
show("Blobs", out)
wait(0)
close()
