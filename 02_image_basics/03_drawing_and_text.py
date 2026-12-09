"""Draw lines, rectangles, circles, ellipses, polygons, arrows, markers and text on a canvas."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, show, wait

canvas = np.full((420, 640, 3), 255, np.uint8)  # white BGR canvas

cv2.line(canvas, (20, 20), (300, 20), (255, 0, 0), 3)                           # blue line, thickness 3
cv2.arrowedLine(canvas, (20, 60), (300, 60), (0, 128, 0), 2, tipLength=0.08)
cv2.rectangle(canvas, (20, 90), (200, 200), (0, 0, 255), 2)                      # outline
cv2.rectangle(canvas, (220, 90), (300, 200), (0, 200, 255), -1)                  # thickness -1 = filled
cv2.circle(canvas, (420, 140), 60, (200, 0, 200), 3, lineType=cv2.LINE_AA)       # anti-aliased
cv2.ellipse(canvas, (540, 140), (70, 40), 30, 0, 270, (0, 150, 150), -1)         # rotated partial ellipse

pts = np.array([[60, 260], [160, 240], [200, 330], [100, 380], [30, 320]], np.int32)
cv2.polylines(canvas, [pts], isClosed=True, color=(120, 60, 0), thickness=2)
cv2.fillPoly(canvas, [pts + (220, 0)], (90, 200, 90))
for i, m in enumerate([cv2.MARKER_CROSS, cv2.MARKER_STAR, cv2.MARKER_DIAMOND, cv2.MARKER_TRIANGLE_UP]):
    cv2.drawMarker(canvas, (480 + 40 * i, 260), (0, 0, 0), m, 24, 2)

fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX]
for i, f in enumerate(fonts):
    cv2.putText(canvas, f"OpenCV text {i}", (430, 320 + 35 * i), f, 0.7, (30, 30, 30), 1, cv2.LINE_AA)

(tw, th), baseline = cv2.getTextSize("measured", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
print("text size:", tw, th, "baseline:", baseline)

show("Drawing", canvas)
wait(0)
close()
