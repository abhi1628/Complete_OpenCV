"""Viola-Jones Haar cascades: classic real-time face and eye detection (no deep learning).

On OpenCV 5 CascadeClassifier lives in opencv-contrib-python; on 4.x it is in the main package.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, haar_cascade, load, show, wait

face_cascade = haar_cascade("haarcascade_frontalface_default.xml")
eye_cascade = haar_cascade("haarcascade_eye.xml")

results = []
for name in ("originals/avengers.png", "originals/lenna.jpg"):
    img = load(name)
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    # scaleFactor: image pyramid step; minNeighbors: overlapping hits needed to accept a face
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(30, 30))
    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        roi = gray[y:y + h // 2 + h // 6, x:x + w]  # eyes are in the upper half of a face
        for ex, ey, ew, eh in eye_cascade.detectMultiScale(roi, 1.1, 8, minSize=(w // 10, w // 10)):
            cv2.rectangle(img, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 1)
    print(f"{name}: {len(faces)} faces")
    results.append((img, f"{name.split('/')[-1]}: {len(faces)} faces"))

show("Haar cascades", grid([r[0] for r in results], [r[1] for r in results], cols=2, cell_width=500))
wait(0)
close()
