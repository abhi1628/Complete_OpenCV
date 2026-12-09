"""Compare keypoint detectors/descriptors: FAST, ORB, SIFT, AKAZE (count, speed, descriptor size)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import cv2

from cv_helpers import close, create_feature, grid, load, show, wait

img = load("graf1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

detectors = {
    "FAST": cv2.FastFeatureDetector_create(threshold=25),   # corners only, no descriptor
    "ORB": cv2.ORB_create(nfeatures=1000),                    # FAST + rotated BRIEF, binary 32 bytes
    "SIFT": cv2.SIFT_create(),                                # DoG blobs, 128 floats, patent expired 2020
    "AKAZE": create_feature("AKAZE"),                         # nonlinear scale space, binary
}
tiles, titles = [], []
for name, det in detectors.items():
    t = time.perf_counter()
    if name == "FAST":
        kps, desc = det.detect(gray, None), None
    else:
        kps, desc = det.detectAndCompute(gray, None)
    ms = (time.perf_counter() - t) * 1000
    shape = "none" if desc is None else f"{desc.shape[1]} x {desc.dtype}"
    print(f"{name:6s} {len(kps):5d} keypoints  {ms:7.1f} ms  descriptor: {shape}")
    vis = cv2.drawKeypoints(img, kps, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    tiles.append(vis)
    titles.append(f"{name}: {len(kps)} kp, {ms:.0f} ms")
show("Keypoint detectors", grid(tiles, titles, cols=2, cell_width=420))
wait(0)
close()
