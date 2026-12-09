"""Calibrate a camera from chessboard photos: intrinsic matrix K, distortion coefficients, RMS error.

To calibrate your own camera: print a 9x6 inner-corner chessboard, take 15-20 photos from different
angles, put them in a folder and pass it:  python 01_calibrate_camera.py path/to/folder
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from calib_utils import PATTERN, calibrate
from cv_helpers import close, grid, output_dir, show, wait

paths = sorted(Path(sys.argv[1]).glob("*.jpg")) if len(sys.argv) > 1 else None
rms, K, dist, rvecs, tvecs, used, obj_points, img_points = calibrate(paths)
print(f"used {len(used)} images with a detected {PATTERN[0]}x{PATTERN[1]} board")
print(f"RMS reprojection error: {rms:.3f} px (good calibrations are < 0.5 px)")
print("camera matrix K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]:\n", K.round(2))
print("distortion (k1, k2, p1, p2, k3):", dist.ravel().round(4))

# per-image reprojection error: project the 3-D board with the estimated pose and compare
errors = []
for objp, imgp, r, t in zip(obj_points, img_points, rvecs, tvecs):
    proj, _ = cv2.projectPoints(objp, r, t, K, dist)
    proj, imgp = proj.reshape(-1, 2), imgp.reshape(-1, 2)  # OpenCV 4 and 5 return different shapes
    errors.append(float(np.sqrt(np.mean(np.sum((imgp - proj) ** 2, axis=1)))))
for p, e in zip(used, errors):
    print(f"  {p.name:12s} RMS error {e:.4f} px")

fs = cv2.FileStorage(str(output_dir() / "camera.yml"), cv2.FILE_STORAGE_WRITE)
fs.write("K", K)
fs.write("dist", dist)
fs.write("rms", rms)
fs.release()
print("saved camera.yml")

tiles = []
for p, corners in list(zip(used, img_points))[:6]:
    img = cv2.imread(str(p))
    cv2.drawChessboardCorners(img, PATTERN, corners, True)
    tiles.append(img)
show("Detected corners", grid(tiles, [p.name for p in used[:6]], cols=3, cell_width=280))
wait(0)
close()
