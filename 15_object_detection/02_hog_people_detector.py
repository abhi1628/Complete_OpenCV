"""HOG + linear SVM pedestrian detector (Dalal & Triggs 2005) on frames of the sample video."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, data_path, grid, show, wait

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
print("HOG descriptor length per 64x128 window:", hog.getDescriptorSize())

cap = cv2.VideoCapture(str(data_path("video/vtest.mp4")))
tiles, titles = [], []
for idx in (0, 150, 300):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        continue
    big = cv2.resize(frame, None, fx=1.5, fy=1.5)  # people here are small; HOG's window is 64x128
    rects, weights = hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05)
    rects = (np.array(rects) / 1.5).astype(int).tolist() if len(rects) else []
    weights = np.array(weights).ravel().tolist()
    keep = np.array(cv2.dnn.NMSBoxes(rects, weights, 0.3, 0.4)).flatten() if rects else []
    for i in keep:
        x, y, w, h = rects[i]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    tiles.append(frame)
    titles.append(f"frame {idx}: {len(keep)} people")
    print(f"frame {idx}: {len(rects)} raw windows -> {len(keep)} after NMS")
show("HOG people", grid(tiles, titles, cols=3, cell_width=360))
wait(0)
close()
