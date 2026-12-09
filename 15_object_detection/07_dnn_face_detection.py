"""Face detection with the BlazeFace DNN (bundled, 230 KB) - boxes plus 6 facial landmarks.

Runs on the webcam (or the sample clip) and on a still photo. BlazeFace short-range is built for
faces within about 2 m (selfie / webcam distance); for small faces in a crowd use a
full-range model or the Haar cascade in 01_haar_cascade_faces.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from cv_helpers import close, data_path, is_headless, load, max_frames, open_video, show, show_frame, wait
from cv_models import BlazeFace, draw_detections

detector = BlazeFace(score_threshold=0.6)

photo = load("originals/lenna.jpg")
faces = detector.detect(photo)
for f in faces:
    print(f"face at {f.box} score {f.score:.2f}; landmarks:",
          {n: tuple(int(v) for v in p) for n, p in zip(BlazeFace.KEYPOINTS, f.keypoints)})
show("BlazeFace photo", draw_detections(photo, faces))

# webcam if available; headless default is an animated clip with large faces
if len(sys.argv) > 1:
    source = sys.argv[1]
else:
    source = data_path("video/megamind.mp4") if is_headless() else None
cap = open_video(source)
limit, i, with_face = max_frames(200), 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    dets = detector.detect(frame)
    with_face += bool(dets)
    show_frame("BlazeFace video (q to quit)", draw_detections(frame, dets), i, save_every=50)
    if wait(1) == ord("q") or (limit and i >= limit):
        break
cap.release()
close()
print(f"faces found in {with_face}/{i} frames")
