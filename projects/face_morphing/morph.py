"""Morph one face into another using 478 face-mesh landmarks and Delaunay triangles.

Rebuilt from the Face_Morphing repository. The original (original/morph.py) moved three hand-picked
points with one global affine transform; here every frame is built the standard way:

  1. find 478 landmarks on both faces (plus 8 points on the image border)
  2. for t in 0..1, interpolate the point sets:  P(t) = (1 - t) * P_a + t * P_b
  3. triangulate P(t) once (Delaunay) and warp every triangle of both images onto P(t)
  4. cross-dissolve the two warped images:  (1 - t) * A + t * B

Usage
  python morph.py                                    # data/faces/daniel.jpg -> data/faces/ledger.jpg
  python morph.py face_a.jpg face_b.jpg --frames 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, data_path, grid, load, output_dir, show, show_frame, video_writer, wait
from cv_landmarks import FaceMesh, delaunay_triangles

SIZE = 512


def face_points(mesh: FaceMesh, img: np.ndarray, name: str) -> np.ndarray:
    faces = mesh.detect(img)
    if not faces:
        raise SystemExit(f"no face found in {name}")
    face = max(faces, key=lambda f: f.box[2] * f.box[3])
    pts = face.landmarks[:468]   # leave out the iris points, they sit on top of the eye points
    h, w = img.shape[:2]
    border = [(0, 0), (w // 2, 0), (w - 1, 0), (w - 1, h // 2), (w - 1, h - 1), (w // 2, h - 1), (0, h - 1),
              (0, h // 2)]
    return np.vstack([pts, border]).astype(np.float32)


def warp_triangle(src, dst, t_src, t_dst):
    """Affine-warp triangle t_src of src onto triangle t_dst of dst (only inside its bounding box)."""
    x, y, w, h = cv2.boundingRect(t_dst)
    if w == 0 or h == 0:
        return
    sx, sy, sw, sh = cv2.boundingRect(t_src)
    M = cv2.getAffineTransform((t_src - [sx, sy]).astype(np.float32), (t_dst - [x, y]).astype(np.float32))
    patch = cv2.warpAffine(src[sy:sy + sh, sx:sx + sw], M, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(t_dst - [x, y]).astype(np.int32), 255, cv2.LINE_AA)
    roi = dst[y:y + h, x:x + w]
    m = (mask[..., None] / 255.0)[: roi.shape[0], : roi.shape[1]]
    roi[:] = roi * (1 - m) + patch[: roi.shape[0], : roi.shape[1]] * m


def morph(a, b, pa, pb, t, tris):
    """a, b: float32 images of the same size; pa, pb: matching (N, 2) points; t in [0, 1]."""
    pt = (1 - t) * pa + t * pb
    wa, wb = np.zeros_like(a), np.zeros_like(b)
    for tri in tris:
        warp_triangle(a, wa, pa[tri], pt[tri])
        warp_triangle(b, wb, pb[tri], pt[tri])
    return np.clip((1 - t) * wa + t * wb, 0, 255).astype(np.uint8)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("face_a", nargs="?", default=str(data_path("faces/daniel.jpg")))
    p.add_argument("face_b", nargs="?", default=str(data_path("faces/ledger.jpg")))
    p.add_argument("--frames", type=int, default=30, help="frames from A to B")
    a = p.parse_args(argv)

    # both images go to the same size first (the original warped B into A's size without resizing it)
    img_a = cv2.resize(load(Path(a.face_a).resolve()), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img_b = cv2.resize(load(Path(a.face_b).resolve()), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mesh = FaceMesh()
    pa, pb = face_points(mesh, img_a, a.face_a), face_points(mesh, img_b, a.face_b)
    # one triangulation (of the average shape) used for every frame, so triangles never flip between frames
    tris = delaunay_triangles((pa + pb) / 2, (SIZE, SIZE))
    print(f"{len(pa)} points, {len(tris)} triangles")

    fa, fb = img_a.astype(np.float32), img_b.astype(np.float32)
    writer = video_writer(output_dir("morph") / "morph.mp4", 15, (SIZE, SIZE))
    frames = []
    ts = np.linspace(0, 1, a.frames)
    for i, t in enumerate(np.concatenate([ts, ts[::-1]])):   # A -> B -> A, loops nicely
        frame = morph(fa, fb, pa, pb, float(t), tris)
        writer.write(frame)
        if i < a.frames:
            frames.append(frame)
        show_frame("morph (q to quit)", frame, i + 1)
        if wait(25) == ord("q"):
            break
    writer.release()

    picks = [round(k * (a.frames - 1) / 4) for k in range(5)]
    strip = grid([frames[k] for k in picks], [f"t = {ts[k]:.2f}" for k in picks], cols=5)
    show("morph_steps", strip, save=True)
    wait(0)
    close()
    print("wrote outputs/morph/morph.mp4")


if __name__ == "__main__":
    main()
