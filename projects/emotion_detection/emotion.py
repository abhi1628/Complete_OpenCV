"""Recognise facial expressions (7 emotions) in photos or live video with a small CNN in cv2.dnn.

Rebuilt from the Emotion_Detection repository. The network is the one trained in the original
notebooks on FER2013 (48x48 grey faces, 53-57 % test accuracy), converted from Keras to ONNX by
convert_model.py, so running it needs OpenCV only, not TensorFlow.

Usage
  python emotion.py                       # webcam, else data/video/megamind.mp4
  python emotion.py --image               # the four test photos in data/emotions/
  python emotion.py --image me.jpg group.jpg
  python emotion.py --source clip.mp4 --detector haar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import DATA, FACE_VIDEO, FPS, MODELS, close, grid, haar_cascade, is_live, load, max_frames, \
    open_video, output_dir, show, show_frame, video_writer, wait
from cv_models import BlazeFace

# FER2013 label order (the "emotion" column of the CSV); the network outputs probabilities in this order
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
COLOURS = [(0, 0, 255), (0, 128, 0), (128, 0, 128), (0, 215, 255), (255, 0, 0), (0, 165, 255), (200, 200, 200)]
MODEL = MODELS / "emotion_cnn.onnx"


class EmotionClassifier:
    def __init__(self, model: Path = MODEL):
        if not model.exists():
            raise SystemExit(f"{model} not found; run convert_model.py on the trained face_model.h5")
        self.net = cv2.dnn.readNet(str(model))

    def __call__(self, gray: np.ndarray, box) -> np.ndarray:
        """Probabilities for one face. gray: whole grey image, box: (x, y, w, h) of the face."""
        x, y, w, h = box
        side = max(w, h)
        cx, cy = x + w / 2, y + h / 2
        # square crop around the face; pad with edge pixels when the face touches the border
        pad = side
        padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = int(cx - side / 2) + pad, int(cy - side / 2) + pad
        face = cv2.resize(padded[y0:y0 + side, x0:x0 + side], (48, 48), interpolation=cv2.INTER_AREA)
        # the model was trained on raw 0-255 values (no rescaling), so none is done here either
        self.net.setInput(cv2.dnn.blobFromImage(face))
        return self.net.forward()[0]


class FaceDetector:
    def __init__(self, kind: str = "dnn"):
        self.kind = kind
        self.model = BlazeFace() if kind == "dnn" else haar_cascade("haarcascade_frontalface_default.xml")

    def __call__(self, img: np.ndarray, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.kind == "dnn":
            return [d.box for d in self.model.detect(img)]
        faces = self.model.detectMultiScale(cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        return [tuple(int(v) for v in f) for f in faces]


def draw(img: np.ndarray, box, probs: np.ndarray, bars: bool = True) -> None:
    x, y, w, h = box
    k = int(np.argmax(probs))
    colour = COLOURS[k]
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, 2)
    text = f"{EMOTIONS[k]} {probs[k]:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x, max(y - th - 10, 0)), (x + tw + 6, max(y, th + 10)), colour, cv2.FILLED)
    cv2.putText(img, text, (x + 3, max(y - 6, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    if not bars:
        return
    # probability bars to the right of the face (or the left, near the image edge)
    bx = x + w + 8 if x + w + 130 < img.shape[1] else max(x - 130, 0)
    for i, (name, p) in enumerate(zip(EMOTIONS, probs)):
        by = y + i * 16
        cv2.rectangle(img, (bx + 58, by + 3), (bx + 58 + int(60 * p), by + 13), COLOURS[i], cv2.FILLED)
        cv2.putText(img, name, (bx, by + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, name, (bx, by + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def tile(img: np.ndarray, probs: np.ndarray | None, size: int = 320) -> np.ndarray:
    """The image fitted into a size x size square, with a bar chart of the probabilities below it."""
    s = size / max(img.shape[:2])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.full((size + 7 * 18 + 10, size, 3), 30, np.uint8)
    y0, x0 = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    if probs is not None:
        for i, (name, p) in enumerate(zip(EMOTIONS, probs)):
            y = size + 8 + i * 18
            cv2.putText(out, name, (10, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.rectangle(out, (80, y + 2), (80 + int(190 * p), y + 14), COLOURS[i], cv2.FILLED)
            cv2.putText(out, f"{p:.0%}", (276, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return out


def run_images(paths, detector, classifier):
    tiles, titles = [], []
    for path in paths:
        img = load(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        boxes = sorted(detector(img, gray), key=lambda b: -b[2] * b[3])   # largest face first
        found, first = [], None
        for box in boxes:
            probs = classifier(gray, box)
            first = probs if first is None else first
            draw(img, box, probs, bars=False)
            found.append(f"{EMOTIONS[int(np.argmax(probs))]} {probs.max():.0%}")
        print(f"{Path(path).name}: " + (", ".join(found) if found else "no face found"))
        tiles.append(tile(img, first))
        titles.append(Path(path).name)
    show("emotions", grid(tiles, titles, cols=min(len(tiles), 4)), save=True)
    wait(0)


def run_video(source, detector, classifier, smooth: float = 0.6):
    cap = open_video(source, fallback=FACE_VIDEO)
    mirror = is_live(cap)
    ok, frame = cap.read()
    writer = video_writer(output_dir("emotion") / "emotion.mp4", cap.get(cv2.CAP_PROP_FPS) or 25,
                          (frame.shape[1], frame.shape[0]))
    tracks: list[tuple[tuple[int, int, int, int], np.ndarray]] = []   # last box and smoothed probabilities
    counts = np.zeros(len(EMOTIONS), int)
    limit, i, fps = max_frames(), 0, FPS()
    while ok:
        i += 1
        if mirror:
            frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        new_tracks = []
        for box in detector(frame, gray):
            probs = classifier(gray, box)
            # average with the nearest face of the previous frame, so the label does not flicker
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            near = [p for b, p in tracks
                    if abs(b[0] + b[2] / 2 - cx) < b[2] / 2 and abs(b[1] + b[3] / 2 - cy) < b[3] / 2]
            if near:
                probs = smooth * near[0] + (1 - smooth) * probs
            new_tracks.append((box, probs))
            counts[int(np.argmax(probs))] += 1
            draw(frame, box, probs)
        tracks = new_tracks
        cv2.putText(frame, f"FPS {fps.tick():.0f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        writer.write(frame)
        show_frame("emotion detection (q to quit)", frame, i, save_every=50)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    seen = ", ".join(f"{EMOTIONS[k]} {c}" for k, c in enumerate(counts) if c)
    print(f"{i} frames; face-frames per emotion: {seen or 'no faces'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    p.add_argument("--image", nargs="*", help="classify still images (no paths = data/emotions/*.jpg)")
    p.add_argument("--detector", choices=["dnn", "haar"], default="dnn",
                   help="face detector: BlazeFace (default) or the Haar cascade the original used")
    a = p.parse_args(argv)
    detector, classifier = FaceDetector(a.detector), EmotionClassifier()
    if a.image is not None:
        paths = [Path(x).resolve() for x in a.image] or sorted((DATA / "emotions").glob("*.jpg"))
        run_images(paths, detector, classifier)
    else:
        run_video(a.source, detector, classifier)


if __name__ == "__main__":
    main()
