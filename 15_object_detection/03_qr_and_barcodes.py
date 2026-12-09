"""Generate a QR code with QRCodeEncoder, put it in a photo with perspective, then detect and decode it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

text = "https://opencv.org"
qr = cv2.QRCodeEncoder.create().encode(text)          # 1 px per module
qr = cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
qr = cv2.copyMakeBorder(qr, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)  # quiet zone
qr_bgr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)

# paste it into a scene with a perspective tilt
scene = load("building.jpg")
h, w = qr.shape
dst = np.float32([[120, 60], [330, 90], [320, 300], [110, 280]])
H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
warped = cv2.warpPerspective(qr_bgr, H, (scene.shape[1], scene.shape[0]))
mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (scene.shape[1], scene.shape[0]))
scene[mask > 0] = warped[mask > 0]

detector = cv2.QRCodeDetector()
data, points, straight = detector.detectAndDecode(scene)
print("decoded:", repr(data))
out = scene.copy()
if points is not None and len(data):
    cv2.polylines(out, [points.reshape(-1, 2).astype(np.int32)], True, (0, 255, 0), 3)
    cv2.putText(out, data, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

tiles, titles = [qr, out], ["generated QR", f"detected: {data}"]
if straight is not None:
    tiles.append(straight)
    titles.append("rectified code")

# 1-D barcodes (EAN-13 etc.) use cv2.barcode.BarcodeDetector the same way:
#   ok, infos, types, corners = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(img)
show("QR code", grid(tiles, titles, cols=3, cell_width=320))
wait(0)
close()
