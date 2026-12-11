"""The original three-point morph (original/morph.py), fixed.

One affine transform per frame moves both eyes and the mouth of face A towards face B (and B
towards A) while the images are cross-dissolved. With only three points the rest of the face
cannot follow, so hair, jaw and ears ghost; compare with morph.py, which warps 900+ triangles.

Fixes over the original: no hard-coded Windows paths, the points come from BlazeFace instead of
being typed in by hand, face B is resized to face A's size before warping, the blend weights
(1 - t, t) add up to 1 (the original used 1 - i/300 and (i + 1)/300), and windows are closed.

Usage
  python morph_affine.py                          # daniel.jpg -> ledger.jpg
  python morph_affine.py face_a.jpg face_b.jpg --frames 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, data_path, grid, load, output_dir, show, show_frame, video_writer, wait
from cv_models import BlazeFace


def eyes_and_mouth(detector: BlazeFace, img: np.ndarray, name: str) -> np.ndarray:
    faces = detector.detect(img)
    if not faces:
        raise SystemExit(f"no face found in {name}")
    kp = max(faces, key=lambda d: d.score).keypoints
    return kp[[0, 1, 3]].astype(np.float32)   # right eye, left eye, mouth centre


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("face_a", nargs="?", default=str(data_path("faces/daniel.jpg")))
    p.add_argument("face_b", nargs="?", default=str(data_path("faces/ledger.jpg")))
    p.add_argument("--frames", type=int, default=30)
    a = p.parse_args(argv)

    img_a = load(Path(a.face_a).resolve())
    h, w = img_a.shape[:2]
    img_b = cv2.resize(load(Path(a.face_b).resolve()), (w, h))
    det = BlazeFace()
    pa, pb = eyes_and_mouth(det, img_a, a.face_a), eyes_and_mouth(det, img_b, a.face_b)
    print("eyes and mouth  A:", pa.round().astype(int).tolist(), " B:", pb.round().astype(int).tolist())

    writer = video_writer(output_dir("morph_affine") / "morph_affine.mp4", 15, (w, h))
    frames = []
    for i, t in enumerate(np.linspace(0, 1, a.frames)):
        pt = ((1 - t) * pa + t * pb).astype(np.float32)   # where the three points are at time t
        wa = cv2.warpAffine(img_a, cv2.getAffineTransform(pa, pt), (w, h), borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.warpAffine(img_b, cv2.getAffineTransform(pb, pt), (w, h), borderMode=cv2.BORDER_REPLICATE)
        frame = cv2.addWeighted(wa, 1 - t, wb, t, 0)
        writer.write(frame)
        frames.append(frame)
        show_frame("affine morph (q to quit)", frame, i + 1)
        if wait(25) == ord("q"):
            break
    writer.release()
    picks = [round(k * (len(frames) - 1) / 4) for k in range(5)]
    show("morph_affine_steps", grid([frames[k] for k in picks], [f"step {k}" for k in picks], cols=5), save=True)
    wait(0)
    close()


if __name__ == "__main__":
    main()
