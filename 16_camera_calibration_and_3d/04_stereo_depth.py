"""Stereo vision: compute a disparity map from a rectified left/right pair with StereoBM and StereoSGBM.

depth = focal_length * baseline / disparity, so near objects have large disparity (bright).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

left = load("aloeL.jpg")
right = load("aloeR.jpg")
left = cv2.resize(left, None, fx=0.5, fy=0.5)
right = cv2.resize(right, None, fx=0.5, fy=0.5)
gl, gr = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

num_disp = 16 * 5  # must be divisible by 16
bm = cv2.StereoBM_create(numDisparities=num_disp, blockSize=15)
disp_bm = bm.compute(gl, gr).astype(np.float32) / 16.0  # fixed-point -> pixels

block = 5
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                             P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2,  # smoothness penalties
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                             mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
disp = sgbm.compute(left, right).astype(np.float32) / 16.0
valid = disp > 0
print(f"SGBM valid pixels: {valid.mean():.0%}, disparity range {disp[valid].min():.1f}-{disp[valid].max():.1f} px")


def colour(d):
    v = np.clip(d, 0, None)
    v = cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(v, cv2.COLORMAP_TURBO)


# illustrative depth with made-up focal length / baseline (use stereoCalibrate for real values)
f_px, baseline_m = 700.0, 0.16
depth = np.where(valid, f_px * baseline_m / np.maximum(disp, 1e-3), 0)
print(f"median depth with f={f_px:.0f}px, B={baseline_m}m: {np.median(depth[valid]):.2f} m")
show("Stereo", grid([left, right, colour(disp_bm), colour(disp)],
                    ["left", "right", "StereoBM", "StereoSGBM"], cols=2, cell_width=380))
wait(0)
close()
