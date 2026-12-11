"""Blur faces live with a Haar cascade: the original faceblur.py from the blurface repository, fixed.

Kept short on purpose: it is the minimal version of privacy.py. Use privacy.py for the DNN detector,
pixelation, padding and tracking that stops faces flickering back into view.

Fixes over the original:
  * the cascade came from 'E:\\PythonCodes\\opencv-master\\...' (unescaped backslashes, one machine only);
    it is now loaded from the opencv-python install
  * `faces == ()` breaks when faces are found (detectMultiScale returns a NumPy array): use len(faces)
  * detection ran on the colour frame; cascades are trained on equalised grey images
  * the 91x91 blur kernel was fixed: small faces stayed recognisable at a distance, so it now scales with the face
  * a failed camera read (ret == False) crashed cv.GaussianBlur; the loop now stops cleanly

Usage
  python faceblur.py                 # webcam, else data/video/megamind.mp4
  python faceblur.py --source clip.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from cv_helpers import FACE_VIDEO, close, haar_cascade, max_frames, open_video, output_dir, show_frame, \
    video_writer, wait


def blur_faces(frame, cascade):
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(40, 40))
    for x, y, w, h in faces:
        k = (w // 3) | 1   # odd kernel about a third of the face width
        frame[y:y + h, x:x + w] = cv2.GaussianBlur(frame[y:y + h, x:x + w], (k, k), 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
    if len(faces) == 0:
        cv2.putText(frame, "No Face Found!!", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
    return len(faces)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    a = p.parse_args(argv)
    cascade = haar_cascade("haarcascade_frontalface_default.xml")
    cap = open_video(a.source, fallback=FACE_VIDEO)
    ok, frame = cap.read()
    writer = video_writer(output_dir("faceblur") / "faceblur.mp4", cap.get(cv2.CAP_PROP_FPS) or 25,
                          (frame.shape[1], frame.shape[0]))
    limit, i, with_face = max_frames(), 0, 0
    while ok:
        i += 1
        with_face += blur_faces(frame, cascade) > 0
        writer.write(frame)
        show_frame("Blur Face (q to quit)", frame, i, save_every=60)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    print(f"{i} frames, faces blurred in {with_face}")


if __name__ == "__main__":
    main()
