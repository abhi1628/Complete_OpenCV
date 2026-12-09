"""Corner detection: Harris response map, Shi-Tomasi 'good features to track' and sub-pixel refinement."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("blox.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Harris: R = det(M) - k * trace(M)^2 for the structure tensor M of each window
harris = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)
harris_img = img.copy()
harris_img[harris > 0.01 * harris.max()] = (0, 0, 255)
print("Harris corner pixels:", int(np.sum(harris > 0.01 * harris.max())))

# Shi-Tomasi: score = min(lambda1, lambda2); returns the N strongest, well-separated corners
corners = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=0.01, minDistance=10)
corners = corners.reshape(-1, 2)
shi = img.copy()
for x, y in corners:
    cv2.circle(shi, (int(x), int(y)), 4, (0, 255, 0), -1)

# refine to sub-pixel accuracy (used by calibration)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
refined = cv2.cornerSubPix(gray, corners.reshape(-1, 1, 2).astype(np.float32).copy(), (5, 5), (-1, -1), criteria)
shift = np.linalg.norm(refined.reshape(-1, 2) - corners, axis=1)
print(f"Shi-Tomasi corners: {len(corners)}, mean sub-pixel shift {shift.mean():.2f} px")

show("Corners", grid([img, harris_img, shi], ["input", "Harris (red)", "Shi-Tomasi (green)"], cols=3, cell_width=300))
wait(0)
close()
