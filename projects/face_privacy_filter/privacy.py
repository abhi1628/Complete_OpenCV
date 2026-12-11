"""Face privacy filter: find every face in photos or video and blur / pixelate it before sharing.

Detectors
  dnn   BlazeFace (cv_models.BlazeFace) - robust to pose and lighting, best for faces near the camera
  haar  Viola-Jones cascade - finds many small frontal faces (group photos, posters)
  auto  both, merged with non-maximum suppression (default)
Video gets temporal smoothing: a face box is kept for a few frames after it was last seen, so a
single missed detection does not briefly reveal the face.

Usage
  python privacy.py                                  # demo: data/originals/avengers.png + megamind clip
  python privacy.py photo.jpg --effect pixelate
  python privacy.py --video 0                        # webcam (falls back to the sample clip)
  python privacy.py --video clip.mp4 --detector dnn --effect blur
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import FACE_VIDEO, close, data_path, grid, haar_cascade, max_frames, open_video, output_dir, show, \
    show_frame, video_writer, wait
from cv_models import BlazeFace

Box = tuple[int, int, int, int]


class FaceFinder:
    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self.dnn = BlazeFace(score_threshold=0.55) if mode in ("auto", "dnn") else None
        self.haar = None
        if mode in ("auto", "haar"):
            try:
                self.haar = haar_cascade("haarcascade_frontalface_default.xml")
            except RuntimeError as exc:  # OpenCV 5 without contrib
                print(f"[info] {exc}; using the DNN only")
                if mode == "haar":
                    raise

    def __call__(self, img: np.ndarray) -> list[Box]:
        boxes, scores = [], []
        if self.dnn is not None:
            for d in self.dnn.detect(img):
                boxes.append(d.box)
                scores.append(d.score)
        if self.haar is not None:
            gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            min_side = max(24, min(img.shape[:2]) // 40)
            for b in self.haar.detectMultiScale(gray, 1.1, 6, minSize=(min_side, min_side)):
                boxes.append(tuple(int(v) for v in b))
                scores.append(0.5)
        if not boxes:
            return []
        keep = np.array(cv2.dnn.NMSBoxes([list(b) for b in boxes], scores, 0.0, 0.3)).flatten()
        return [boxes[i] for i in keep]


def anonymise(img: np.ndarray, boxes: list[Box], effect: str = "blur", pad: float = 0.15) -> np.ndarray:
    """Apply the effect inside an ellipse slightly larger than each face box."""
    out = img.copy()
    H, W = img.shape[:2]
    for x, y, w, h in boxes:
        px, py = int(w * pad), int(h * pad)
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(W, x + w + px), min(H, y + h + py)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1]
        if effect == "pixelate":
            blocks = 8
            small = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
            filled = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        elif effect == "solid":
            filled = np.full_like(roi, roi.reshape(-1, 3).mean(0).astype(np.uint8))
        else:  # blur: kernel proportional to face size so big faces are not just softened
            k = max(15, (max(roi.shape[:2]) // 3) | 1)
            filled = cv2.GaussianBlur(roi, (k, k), 0)
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(mask, (roi.shape[1] // 2, roi.shape[0] // 2), (roi.shape[1] // 2, roi.shape[0] // 2), 0, 0, 360,
                    255, -1)
        mask = cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32)[..., None] / 255.0
        out[y0:y1, x0:x1] = (filled * mask + roi * (1 - mask)).astype(np.uint8)
    return out


def process_image(path: Path, finder: FaceFinder, effect: str) -> int:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    boxes = finder(img)
    result = anonymise(img, boxes, effect)
    out = output_dir("privacy") / f"{path.stem}_{effect}.jpg"
    cv2.imwrite(str(out), result)
    boxed = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)
    print(f"{path.name}: {len(boxes)} face(s) -> {out.name}")
    show(f"privacy {path.stem}", grid([boxed, result], [f"{len(boxes)} faces found", effect], cols=2, cell_width=480))
    return len(boxes)


def process_video(source, finder: FaceFinder, effect: str, hold: int = 5) -> None:
    cap = open_video(source, fallback=FACE_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ok, frame = cap.read()
    out_path = output_dir("privacy") / f"video_{effect}.mp4"
    writer = video_writer(out_path, fps, (frame.shape[1], frame.shape[0]))
    tracks: list[list] = []  # [box, frames_since_seen]
    limit, i, covered = max_frames(300), 0, 0
    while ok:
        i += 1
        found = finder(frame)
        # temporal smoothing: match new boxes to remembered ones by IoU, age the rest
        for t in tracks:
            t[1] += 1
        for b in found:
            best = max(tracks, key=lambda t: _iou(t[0], b), default=None)
            if best is not None and _iou(best[0], b) > 0.3:
                best[0], best[1] = b, 0
            else:
                tracks.append([b, 0])
        tracks = [t for t in tracks if t[1] <= hold]
        boxes = [t[0] for t in tracks]
        covered += bool(boxes)
        result = anonymise(frame, boxes, effect)
        if not boxes:  # as in the original faceblur.py
            cv2.putText(result, "No face found", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
        writer.write(result)
        show_frame("privacy video (q to quit)", result, i, save_every=100)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    cap.release()
    writer.release()
    close()
    print(f"video: {i} frames, faces hidden in {covered} -> {out_path.name}")


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def main(argv=None):
    p = argparse.ArgumentParser(description="Blur or pixelate faces in photos and video")
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--video", help="camera index or video path")
    p.add_argument("--detector", choices=("auto", "dnn", "haar"), default="auto")
    p.add_argument("--effect", choices=("blur", "pixelate", "solid"), default="blur")
    a = p.parse_args(argv)
    finder = FaceFinder(a.detector)
    if not a.images and a.video is None:  # demo mode
        process_image(data_path("originals/avengers.png"), finder, "pixelate")
        process_video(data_path("video/megamind.mp4"), finder, a.effect)
    for path in a.images:
        process_image(path, finder, a.effect)
    if a.video is not None:
        process_video(a.video, finder, a.effect)
    wait(0)
    close()


if __name__ == "__main__":
    main()
