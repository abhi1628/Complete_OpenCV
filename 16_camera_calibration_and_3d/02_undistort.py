"""Remove lens distortion with the calibration result (undistort and the faster remap approach)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from calib_utils import calibrate
from cv_helpers import DATA, close, grid, show, wait

rms, K, dist, *_ = calibrate()
img = cv2.imread(str(DATA / "calibration" / "left12.jpg"))
h, w = img.shape[:2]

# alpha=0 crops to valid pixels only, alpha=1 keeps every source pixel (black borders)
new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=1, newImgSize=(w, h))
undist = cv2.undistort(img, K, dist, None, new_K)

# for video: compute the pixel maps once, then remap every frame (much faster)
map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_16SC2)
remapped = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
x, y, rw, rh = roi
cropped = remapped[y:y + rh, x:x + rw]
print("valid ROI after undistortion:", roi)

# straight lines in the world should now be straight: draw a reference line on both
for im in (img, undist):
    cv2.line(im, (0, 40), (w, 40), (0, 0, 255), 1)
show("Undistortion", grid([img, undist, cropped], ["original (barrel distortion)", "undistorted alpha=1",
                                                   "remap + crop to ROI"], cols=3, cell_width=320))
wait(0)
close()
