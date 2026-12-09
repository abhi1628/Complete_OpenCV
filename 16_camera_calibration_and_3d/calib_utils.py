"""Shared chessboard calibration used by the scripts in this folder (not meant to be run directly)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import DATA

PATTERN = (9, 6)       # inner corners per row, per column of the sample chessboard
SQUARE_SIZE = 1.0      # use real units (e.g. 25 mm) to get metric translations
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def board_points(pattern=PATTERN, square=SQUARE_SIZE) -> np.ndarray:
    """3-D coordinates of the corners on the board plane (Z = 0)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return objp


def find_corners(gray: np.ndarray, pattern=PATTERN):
    found, corners = cv2.findChessboardCorners(gray, pattern, None)
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
    return found, corners


def calibrate(image_paths=None, pattern=PATTERN):
    """Return (rms, K, dist, rvecs, tvecs, used_paths) from chessboard photos."""
    image_paths = image_paths or sorted((DATA / "calibration").glob("left*.jpg"))
    objp = board_points(pattern)
    obj_points, img_points, used = [], [], []
    size = None
    for p in image_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        found, corners = find_corners(gray, pattern)
        if found:
            obj_points.append(objp)
            img_points.append(corners)
            used.append(p)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    return rms, K, dist, rvecs, tvecs, used, obj_points, img_points
