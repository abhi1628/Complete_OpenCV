"""Face mesh: 478 landmarks per face, plus blink counting, mouth opening and head pose.

Rebuilt from the FacialLandmarks repository (FacialLandmarkDetection.py). The original drew the
MediaPipe tesselation; this version runs the same face-landmark model through cv2.dnn and adds three
things you can measure from the points:

  * eye aspect ratio (EAR)  - drops sharply when the eye closes, used to count blinks
  * mouth open ratio        - inner-lip gap divided by mouth width
  * head pose               - yaw / pitch / roll from solvePnP against a generic 3-D face model

Usage
  python face_mesh.py                          # webcam, else data/video/megamind.mp4
  python face_mesh.py --image data/faces/ally.jpg
  python face_mesh.py --source clip.mp4 --style points
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import FACE_VIDEO, FPS, close, data_path, is_live, load, max_frames, open_video, output_dir, show, \
    show_frame, video_writer, wait
from cv_landmarks import LEFT_EYE_EAR, LEFT_IRIS, RIGHT_EYE_EAR, RIGHT_IRIS, FaceMesh, delaunay_triangles, \
    eye_aspect_ratio, head_pose, mouth_open_ratio

BLINK_EAR = 0.20      # below this the eye counts as closed
SAMPLE_IMAGES = ["faces/daniel.jpg", "originals/lenna.jpg", "faces/joker.jpg", "faces/butler.jpg"]


def draw_mesh(img, pts, style="mesh"):
    if style == "mesh":
        for tri in delaunay_triangles(pts[:468], (img.shape[1], img.shape[0])):
            cv2.polylines(img, [pts[tri].astype(np.int32)], True, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        for x, y in pts[:468].astype(int):
            cv2.circle(img, (int(x), int(y)), 1, (200, 200, 200), cv2.FILLED)
    for idx in (RIGHT_EYE_EAR, LEFT_EYE_EAR):
        for x, y in pts[idx].astype(int):
            cv2.circle(img, (int(x), int(y)), 2, (0, 255, 255), cv2.FILLED)
    for c in (RIGHT_IRIS, LEFT_IRIS):   # iris centre + the 4 points around it give its radius
        r = np.linalg.norm(pts[c + 1:c + 5] - pts[c], axis=1).mean()
        cv2.circle(img, tuple(pts[c].astype(int)), max(int(r), 2), (255, 0, 255), 1, cv2.LINE_AA)


def draw_axes(img, pts, rvec, tvec):
    w, h = img.shape[1], img.shape[0]
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
    axes = np.float64([[0, 0, 0], [50, 0, 0], [0, -50, 0], [0, 0, -50]])  # x right, y up, z towards camera
    p, _ = cv2.projectPoints(axes, rvec, tvec, K, np.zeros(4))
    p = p.reshape(-1, 2).astype(int)
    for end, colour in zip(p[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.arrowedLine(img, tuple(p[0]), tuple(end), colour, 2, cv2.LINE_AA, tipLength=0.2)


def measure(img, face):
    pts = face.landmarks
    ear = (eye_aspect_ratio(pts, RIGHT_EYE_EAR) + eye_aspect_ratio(pts, LEFT_EYE_EAR)) / 2
    mouth = mouth_open_ratio(pts)
    yaw, pitch, roll, rvec, tvec = head_pose(pts, (img.shape[1], img.shape[0]))
    return {"ear": ear, "mouth": mouth, "yaw": yaw, "pitch": pitch, "roll": roll, "rvec": rvec, "tvec": tvec}


def annotate(img, faces, style="mesh", extra=""):
    for face in faces:
        m = measure(img, face)
        draw_mesh(img, face.landmarks, style)
        draw_axes(img, face.landmarks, m["rvec"], m["tvec"])
        x, y, w, h = face.box
        text = [f"EAR {m['ear']:.2f}  mouth {m['mouth']:.2f}",
                f"yaw {m['yaw']:+.0f}  pitch {m['pitch']:+.0f}  roll {m['roll']:+.0f}"]
        for j, t in enumerate(text):
            org = (max(x, 5), max(y - 30 + 18 * j, 15))
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if extra:
        cv2.putText(img, extra, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


def run_images(mesh, paths, style):
    for path in paths:
        img = load(path)
        faces = mesh.detect(img)
        for f in faces:
            m = measure(img, f)
            print(f"{Path(path).name}: face {f.score:.2f}, EAR {m['ear']:.2f}, mouth {m['mouth']:.2f}, "
                  f"yaw {m['yaw']:+.0f}, pitch {m['pitch']:+.0f}, roll {m['roll']:+.0f}")
        if not faces:
            print(f"{Path(path).name}: no face found")
        out = annotate(img, faces, style)
        show(f"{Path(path).stem}_mesh", out, save=True)
    wait(0)


def run_video(mesh, source, style):
    cap = open_video(source, fallback=FACE_VIDEO)
    mirror = is_live(cap)
    ok, frame = cap.read()
    writer = video_writer(output_dir("face_mesh") / "face_mesh.mp4", cap.get(cv2.CAP_PROP_FPS) or 25,
                          (frame.shape[1], frame.shape[0]))
    blinks, closed, mouth_open, fps = 0, False, 0, FPS()
    limit, i = max_frames(), 0
    while ok:
        i += 1
        if mirror:
            frame = cv2.flip(frame, 1)
        faces = mesh.detect(frame)
        if faces:
            m = measure(frame, faces[0])
            # a blink = EAR falls below the threshold and comes back up
            if m["ear"] < BLINK_EAR:
                closed = True
            elif closed:
                blinks, closed = blinks + 1, False
            mouth_open += m["mouth"] > 0.3
        annotate(frame, faces, style, f"blinks {blinks}   FPS {fps.tick():.0f}")
        writer.write(frame)
        show_frame("face mesh (q to quit)", frame, i, save_every=50)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    print(f"{i} frames: {blinks} blinks, mouth open in {mouth_open} frames")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    p.add_argument("--image", nargs="*", help="run on still images instead (no paths = bundled samples)")
    p.add_argument("--style", choices=["mesh", "points"], default="mesh")
    a = p.parse_args(argv)
    mesh = FaceMesh()
    if a.image is not None:
        run_images(mesh, [Path(p).resolve() for p in a.image] or [data_path(s) for s in SAMPLE_IMAGES], a.style)
    else:
        run_video(mesh, a.source, a.style)


if __name__ == "__main__":
    main()
