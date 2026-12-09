"""ArUco fiducial markers: generate a dictionary of markers, detect them in a warped image, read their IDs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, show, wait

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # 4x4 bits, 50 IDs
ids = [3, 7, 21, 42]
sheet = np.full((520, 520), 255, np.uint8)
for k, marker_id in enumerate(ids):
    m = cv2.aruco.generateImageMarker(dictionary, marker_id, 180)
    r, c = divmod(k, 2)
    sheet[60 + r * 240:240 + r * 240, 60 + c * 240:240 + c * 240] = m

# simulate a photo: perspective tilt + blur + noise
src = np.float32([[0, 0], [519, 0], [519, 519], [0, 519]])
dst = np.float32([[60, 40], [470, 90], [500, 480], [20, 430]])
photo = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(src, dst), (520, 520), borderValue=200)
photo = cv2.GaussianBlur(photo, (3, 3), 0)
photo = np.clip(photo + np.random.default_rng(0).normal(0, 6, photo.shape), 0, 255).astype(np.uint8)

detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
corners, found_ids, rejected = detector.detectMarkers(photo)
print("found ids:", sorted(found_ids.ravel().tolist()) if found_ids is not None else [])
out = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
cv2.aruco.drawDetectedMarkers(out, corners, found_ids)
show("ArUco", grid([sheet, out], ["generated sheet", f"detected {0 if found_ids is None else len(found_ids)}"],
                   cols=2, cell_width=400))
wait(0)
close()
