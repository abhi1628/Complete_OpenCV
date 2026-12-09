"""Find a known object in a scene: SIFT matches -> RANSAC homography -> project the object outline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, load, show, wait

MIN_MATCHES = 10
obj = load("box.png", cv2.IMREAD_GRAYSCALE)
scene_color = load("box_in_scene.png")
scene = cv2.cvtColor(scene_color, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
k1, d1 = sift.detectAndCompute(obj, None)
k2, d2 = sift.detectAndCompute(scene, None)
matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
good = [m for m, n in matches if m.distance < 0.7 * n.distance]

if len(good) < MIN_MATCHES:
    raise SystemExit(f"not enough matches: {len(good)}")

src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
# RANSAC: fit H on random 4-point samples, keep the model with most inliers (reprojection error < 5 px)
H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
inliers = int(inlier_mask.sum())
print(f"good matches: {len(good)}, RANSAC inliers: {inliers} ({inliers / len(good):.0%})")
print("homography:\n", H.round(3))

h, w = obj.shape
corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
projected = cv2.perspectiveTransform(corners, H)
cv2.polylines(scene_color, [np.int32(projected)], True, (0, 255, 0), 3, cv2.LINE_AA)
vis = cv2.drawMatches(obj, k1, scene_color, k2, good, None, matchColor=(0, 200, 0), singlePointColor=None,
                      matchesMask=inlier_mask.ravel().tolist(), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
show("Object found with homography", vis)
wait(0)
close()
