"""People counter: detect pedestrians, track them across frames and count line crossings in each direction.

Detection  EfficientDet-Lite0 via cv2.dnn ("person" class)  - or the classic HOG+SVM with --detector hog
Tracking   centroid tracker: greedy nearest-centroid matching with a distance gate; a track is
           dropped after --max-missed frames without a match
Counting   a track is counted once when its centroid crosses the counting line; the side it came
           from gives the direction
Outputs    outputs/people_counter/counted.mp4, tracks.csv, and a summary on stdout

Usage
  python people_counter.py                                   # data/video/vtest.mp4
  python people_counter.py --source 0                        # webcam (falls back to the sample)
  python people_counter.py --line 0.55 --orientation horizontal --detector hog
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, data_path, max_frames, open_video, output_dir, show, show_frame, video_writer, wait


# --------------------------------------------------------------------------- detectors
class DnnPersonDetector:
    def __init__(self, score=0.35):
        from cv_models import EfficientDetLite0
        self.model = EfficientDetLite0(score_threshold=score)

    def __call__(self, frame):
        return [d.box for d in self.model.detect(frame) if d.label == "person"]


class HogPersonDetector:
    def __init__(self, upscale=1.5):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.upscale = upscale

    def __call__(self, frame):
        big = cv2.resize(frame, None, fx=self.upscale, fy=self.upscale)
        rects, weights = self.hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        rects = (np.array(rects) / self.upscale).astype(int).tolist()
        keep = np.array(cv2.dnn.NMSBoxes(rects, np.array(weights).ravel().tolist(), 0.3, 0.4)).flatten()
        return [tuple(rects[i]) for i in keep]


# --------------------------------------------------------------------------- tracking
@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    history: list[tuple[int, int]] = field(default_factory=list)
    missed: int = 0
    counted: str = ""      # "", "in" or "out"
    first_frame: int = 0
    last_frame: int = 0

    @property
    def centroid(self):
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


class CentroidTracker:
    def __init__(self, max_distance=60, max_missed=8):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.finished: list[Track] = []
        self.next_id = 1

    def update(self, boxes, frame_idx):
        cents = [(x + w // 2, y + h // 2) for x, y, w, h in boxes]
        ids = list(self.tracks)
        pairs = []
        for ti in ids:
            tc = self.tracks[ti].centroid
            for di, c in enumerate(cents):
                d = float(np.hypot(tc[0] - c[0], tc[1] - c[1]))
                if d <= self.max_distance:
                    pairs.append((d, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):   # greedy: closest pairs first
            if ti in used_t or di in used_d:
                continue
            t = self.tracks[ti]
            t.box, t.missed, t.last_frame = boxes[di], 0, frame_idx
            t.history.append(t.centroid)
            used_t.add(ti)
            used_d.add(di)
        for ti in ids:
            if ti not in used_t:
                self.tracks[ti].missed += 1
                if self.tracks[ti].missed > self.max_missed:
                    self.finished.append(self.tracks.pop(ti))
        for di, box in enumerate(boxes):
            if di not in used_d:
                t = Track(self.next_id, box, first_frame=frame_idx, last_frame=frame_idx)
                t.history.append(t.centroid)
                self.tracks[t.id] = t
                self.next_id += 1
        return [t for t in self.tracks.values() if t.missed == 0]


# --------------------------------------------------------------------------- main loop
def run(source, detector_name, line_pos, orientation, limit):
    cap = open_video(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ok, frame = cap.read()
    H, W = frame.shape[:2]
    detector = DnnPersonDetector() if detector_name == "dnn" else HogPersonDetector()
    tracker = CentroidTracker(max_distance=0.08 * max(W, H))
    vertical = orientation == "vertical"
    line = int((W if vertical else H) * line_pos)
    counts = {"in": 0, "out": 0}
    out = output_dir("people_counter")
    writer = video_writer(out / "counted.mp4", fps, (W, H))
    colours = np.random.default_rng(1).integers(60, 255, (512, 3)).tolist()

    i = 0
    while ok:
        i += 1
        active = tracker.update(detector(frame), i)
        for t in tracker.tracks.values():
            if t.counted or len(t.history) < 3:
                continue
            first, now = t.history[0], t.history[-1]
            a, b = (first[0], now[0]) if vertical else (first[1], now[1])
            if a < line <= b:
                t.counted = "in"
            elif a >= line > b:
                t.counted = "out"
            if t.counted:
                counts[t.counted] += 1

        vis = frame
        p1, p2 = ((line, 0), (line, H)) if vertical else ((0, line), (W, line))
        cv2.line(vis, p1, p2, (0, 255, 255), 2)
        for t in active:
            col = colours[t.id % 512]
            x, y, w, h = t.box
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            cv2.putText(vis, f"#{t.id}{' ' + t.counted if t.counted else ''}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            pts = np.array(t.history[-30:], np.int32)
            cv2.polylines(vis, [pts], False, col, 2)
        label = "right" if vertical else "down"
        cv2.rectangle(vis, (0, 0), (W, 32), (0, 0, 0), -1)
        cv2.putText(vis, f"{label}/in: {counts['in']}   back/out: {counts['out']}   on screen: {len(active)}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        writer.write(vis)
        show_frame("people counter (q to quit)", vis, i, save_every=100)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()

    cap.release()
    writer.release()
    all_tracks = tracker.finished + list(tracker.tracks.values())
    real = [t for t in all_tracks if len(t.history) >= 5]   # ignore flickers
    with open(out / "tracks.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["track_id", "first_frame", "last_frame", "seconds", "points", "counted"])
        for t in sorted(real, key=lambda t: t.id):
            wr.writerow([t.id, t.first_frame, t.last_frame, f"{(t.last_frame - t.first_frame) / fps:.1f}",
                         len(t.history), t.counted])
    show("people counter final", vis)
    close()
    print(f"{i} frames, detector={detector_name}: {len(real)} tracks of 5+ frames")
    print(f"crossed the line: {counts['in']} {label}, {counts['out']} back -> {out}")
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description="Detect, track and count people crossing a line")
    p.add_argument("--source", default=str(data_path("video/vtest.mp4")))
    p.add_argument("--detector", choices=("dnn", "hog"), default="dnn")
    p.add_argument("--line", type=float, default=0.5, help="line position as a fraction of width/height")
    p.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    p.add_argument("--max-frames", type=int, default=None)
    a = p.parse_args(argv)
    detector = a.detector
    if detector == "dnn":
        try:
            DnnPersonDetector()
        except RuntimeError as exc:   # model download not possible -> classic detector
            print(f"[info] {exc}\n[info] falling back to --detector hog")
            detector = "hog"
    run(a.source, detector, a.line, a.orientation, a.max_frames or max_frames())


if __name__ == "__main__":
    main()
