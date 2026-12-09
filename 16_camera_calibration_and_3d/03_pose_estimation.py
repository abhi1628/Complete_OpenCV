"""Estimate the board's 3-D pose with solvePnP and draw axes and a cube on it (basic augmented reality)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from calib_utils import board_points, calibrate, find_corners
from cv_helpers import DATA, close, grid, show, wait

rms, K, dist, *_ = calibrate()
objp = board_points()
cube = np.float32([[0, 0, 0], [0, 3, 0], [3, 3, 0], [3, 0, 0],
                   [0, 0, -3], [0, 3, -3], [3, 3, -3], [3, 0, -3]])  # Z negative = towards the camera

tiles, titles = [], []
for name in ("left02.jpg", "left05.jpg", "left08.jpg", "left12.jpg"):
    img = cv2.imread(str(DATA / "calibration" / name))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = find_corners(gray)
    if not found:
        continue
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)          # board -> camera transform
    R, _ = cv2.Rodrigues(rvec)                                      # rotation vector -> 3x3 matrix
    distance = float(np.linalg.norm(tvec))
    pts, _ = cv2.projectPoints(cube, rvec, tvec, K, dist)
    pts = pts.reshape(-1, 2).astype(np.int32)
    cv2.drawContours(img, [pts[:4]], -1, (0, 200, 0), -1)          # floor
    for a, b in zip(range(4), range(4, 8)):
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (255, 0, 0), 2)  # pillars
    cv2.drawContours(img, [pts[4:]], -1, (0, 0, 255), 2)           # top
    cv2.drawFrameAxes(img, K, dist, rvec, tvec, 2)
    tilt = np.degrees(np.arccos(abs(R[2, 2])))
    print(f"{name}: distance {distance:.1f} squares, board tilt {tilt:.0f} deg")
    tiles.append(img)
    titles.append(f"{name} tilt {tilt:.0f} deg")
show("Pose estimation", grid(tiles, titles, cols=2, cell_width=360))
wait(0)
close()
