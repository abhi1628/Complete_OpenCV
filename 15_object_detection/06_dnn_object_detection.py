"""Object detection with cv2.dnn and EfficientDet-Lite0 (80 COCO classes).

Shows the full detection pipeline: blob -> forward -> decode 19,206 anchor boxes -> score
threshold -> class-aware non-maximum suppression (see cv_models.EfficientDetLite0).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import cv2

from cv_helpers import close, data_path, grid, load, show, wait
from cv_models import EfficientDetLite0, draw_detections

detector = EfficientDetLite0(score_threshold=0.4)
images = [load("messi5.jpg"), load("basketball1.png")]
cap = cv2.VideoCapture(str(data_path("video/vtest.mp4")))
ok, frame = cap.read()
if ok:
    images.append(frame)

tiles = []
for img in images:
    t = time.perf_counter()
    dets = detector.detect(img)
    ms = (time.perf_counter() - t) * 1000
    print(f"{len(dets)} objects in {ms:.0f} ms: " + ", ".join(f"{d.label} {d.score:.2f}" for d in dets))
    tiles.append(draw_detections(img.copy(), dets))
show("DNN detection", grid(tiles, None, cols=3, cell_width=420))
wait(0)
close()
