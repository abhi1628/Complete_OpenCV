"""Match descriptors between two views: brute force (Hamming for ORB), FLANN (SIFT) and Lowe's ratio test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img1 = load("box.png", cv2.IMREAD_GRAYSCALE)           # query object
img2 = load("box_in_scene.png", cv2.IMREAD_GRAYSCALE)  # scene

# ORB + brute force Hamming with cross-check
orb = cv2.ORB_create(1000)
k1, d1 = orb.detectAndCompute(img1, None)
k2, d2 = orb.detectAndCompute(img2, None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
orb_matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)
print(f"ORB  BF cross-check matches: {len(orb_matches)}")
orb_vis = cv2.drawMatches(img1, k1, img2, k2, orb_matches[:40], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

# SIFT + FLANN kd-tree + ratio test: keep m only if it is clearly better than the 2nd best match
sift = cv2.SIFT_create()
s1, e1 = sift.detectAndCompute(img1, None)
s2, e2 = sift.detectAndCompute(img2, None)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))  # 1 = FLANN_INDEX_KDTREE
knn = flann.knnMatch(e1, e2, k=2)
good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
print(f"SIFT FLANN: {len(knn)} candidates -> {len(good)} pass the ratio test (0.75)")
sift_vis = cv2.drawMatches(img1, s1, img2, s2, good, None, matchColor=(0, 255, 0),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

show("Feature matching", grid([orb_vis, sift_vis], ["ORB + BFMatcher (top 40)", f"SIFT + FLANN + ratio ({len(good)})"],
                              cols=1, cell_width=760))
wait(0)
close()
