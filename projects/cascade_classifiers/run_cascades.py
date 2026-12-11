"""Run every useful cascade classifier on sample images and compare Haar with LBP.

Replaces the cascade_classifiers repository, which was a folder of 36 XML files with no code.
The Haar files in it are the same files that ship inside opencv-python (cv2.data.haarcascades),
so they are loaded from there; the five LBP cascades are kept in data/cascades/lbp/.

Usage
  python run_cascades.py                                   # the full comparison on the sample images
  python run_cascades.py --cascade lbpcascade_frontalface_improved.xml --image photo.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from cv_helpers import DATA, SAMPLE_VIDEO, grid, load, show, wait

LBP_DIR = DATA / "cascades" / "lbp"

# (cascade file, sample image, detectMultiScale settings)
JOBS = [
    ("haarcascade_frontalface_default.xml", "originals/avengers.png", dict(scaleFactor=1.05, minNeighbors=5)),
    ("lbpcascade_frontalface.xml", "originals/avengers.png", dict(scaleFactor=1.05, minNeighbors=5)),
    ("haarcascade_frontalface_alt2.xml", "originals/lenna.jpg", dict(scaleFactor=1.1, minNeighbors=5)),
    ("haarcascade_russian_plate_number.xml", "licenseplate_motion.jpg", dict(scaleFactor=1.05, minNeighbors=3)),
    ("haarcascade_fullbody.xml", "vtest", dict(scaleFactor=1.05, minNeighbors=3, minSize=(30, 70))),
]


def load_cascade(name: str) -> cv2.CascadeClassifier:
    if not hasattr(cv2, "CascadeClassifier"):
        raise SystemExit("CascadeClassifier is in opencv-contrib-python on OpenCV 5: pip install opencv-contrib-python")
    for folder in (Path(cv2.data.haarcascades), LBP_DIR, Path.cwd()):
        if (folder / name).exists():
            c = cv2.CascadeClassifier(str(folder / name))
            if c.empty():  # e.g. the old HOG cascades, unsupported since OpenCV 3.0
                raise SystemExit(f"{name} could not be loaded by this OpenCV version")
            return c
    raise SystemExit(f"cascade not found: {name}")


def sample(name: str):
    if name == "vtest":   # first frame of the pedestrian clip
        cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
        ok, frame = cap.read()
        cap.release()
        return frame
    return load(name if Path(name).is_absolute() else DATA / name)


def detect(cascade, img, **kw):
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))  # cascades work on equalised grey images
    t0 = time.perf_counter()
    boxes = cascade.detectMultiScale(gray, **kw)
    return boxes, (time.perf_counter() - t0) * 1000


def draw(img, boxes, colour):
    out = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), colour, 2)
    return out


def compare():
    tiles, titles = [], []
    print(f"{'cascade':40s} {'image':26s} {'found':>5s} {'ms':>7s}")
    for name, image, kw in JOBS:
        img = sample(image)
        boxes, ms = detect(load_cascade(name), img, **kw)
        print(f"{name:40s} {Path(image).name:26s} {len(boxes):5d} {ms:7.1f}")
        colour = (255, 128, 0) if name.startswith("lbp") else (0, 255, 0)
        tiles.append(draw(img, boxes, colour))
        titles.append(f"{name.replace('cascade_', ' ').replace('.xml', '')}: {len(boxes)}")

    # eyes and smiles are small, low-contrast patterns: searched on the whole image they fire everywhere,
    # so look for them only inside a face (eyes in the top half, a smile in the bottom third)
    img = sample("faces/ledger.jpg")
    out = img.copy()
    found = {"face": 0, "eye": 0, "smile": 0}
    faces, _ = detect(load_cascade("haarcascade_frontalface_default.xml"), img, scaleFactor=1.1, minNeighbors=5)
    for x, y, w, h in faces:
        found["face"] += 1
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for kind, (y0, y1), kw, colour in [
                ("eye", (0, h // 2), dict(scaleFactor=1.1, minNeighbors=3), (255, 0, 0)),
                ("smile", (2 * h // 3, h), dict(scaleFactor=1.3, minNeighbors=25), (0, 0, 255))]:
            roi = img[y + y0:y + y1, x:x + w]
            boxes, _ = detect(load_cascade(f"haarcascade_{kind}.xml"), roi, **kw)
            for bx, by, bw, bh in boxes:
                found[kind] += 1
                cv2.rectangle(out, (x + bx, y + y0 + by), (x + bx + bw, y + y0 + by + bh), colour, 2)
    print(f"{'face -> eyes, smile (ledger.jpg)':67s} " + ", ".join(f"{k} {v}" for k, v in found.items()))
    tiles.append(out)
    titles.append(f"face > eye, smile: {found['eye']} eyes, {found['smile']} smile")

    # Haar vs LBP on the same image, timed over 5 runs
    img = sample("originals/avengers.png")
    print("\nHaar vs LBP frontal face on avengers.png (best of 5 runs)")
    for name in ("haarcascade_frontalface_default.xml", "lbpcascade_frontalface.xml"):
        c = load_cascade(name)
        runs = [detect(c, img, scaleFactor=1.05, minNeighbors=5) for _ in range(5)]
        print(f"  {name:40s} {len(runs[0][0]):3d} faces  {min(ms for _, ms in runs):6.1f} ms")
    show("cascades", grid(tiles, titles, cols=4), save=True)
    wait(0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cascade", help="cascade file name (Haar from cv2.data, LBP from data/cascades/lbp) or path")
    p.add_argument("--image", help="image to run it on")
    p.add_argument("--scale", type=float, default=1.1)
    p.add_argument("--neighbors", type=int, default=5)
    a = p.parse_args(argv)
    if not a.cascade:
        return compare()
    img = sample(str(Path(a.image).resolve()) if a.image else "originals/lenna.jpg")
    boxes, ms = detect(load_cascade(a.cascade), img, scaleFactor=a.scale, minNeighbors=a.neighbors)
    print(f"{len(boxes)} detections in {ms:.1f} ms")
    show(Path(a.cascade).stem, draw(img, boxes, (0, 255, 0)), save=True)
    wait(0)


if __name__ == "__main__":
    main()
