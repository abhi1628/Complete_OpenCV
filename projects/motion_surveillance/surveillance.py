"""Motion surveillance: detect moving objects, log motion events, save snapshots and an activity heatmap.

Pipeline per frame
  MOG2 background model -> drop shadows -> open/close -> contours -> boxes above --min-area
Events
  an event starts after `--start` consecutive frames with motion and ends after `--cooldown`
  frames without; each event gets a snapshot (frame with the most moving area) and a CSV row.
Outputs (outputs/surveillance/)
  annotated.mp4, events.csv, heatmap.png, snapshots/event_XX.jpg, summary printed to stdout

Usage
  python surveillance.py                       # webcam if available, else data/video/vtest.mp4
  python surveillance.py --source path.mp4 --min-area 600 --max-frames 500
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

from cv_helpers import close, max_frames, open_video, output_dir, show_frame, video_writer, wait


@dataclass
class Event:
    index: int
    start_frame: int
    end_frame: int = -1
    peak_area: int = 0
    peak_objects: int = 0
    snapshot: np.ndarray | None = field(default=None, repr=False)


class MotionDetector:
    def __init__(self, min_area: int = 400, history: int = 300, var_threshold: float = 32, learning_rate: float = -1):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=True)
        self.min_area = min_area
        self.learning_rate = learning_rate  # -1 = automatic (1 / history)
        self.open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def __call__(self, frame: np.ndarray) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        fg = self.bg.apply(frame, learningRate=self.learning_rate)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]           # 127 = shadow -> background
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.open_k)            # remove speckle noise
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.close_k, iterations=2)  # join body parts
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.min_area]
        return boxes, fg


def run(source, min_area: int, start_after: int, cooldown: int, warmup: int, limit: int | None) -> list[Event]:
    cap = open_video(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("could not read the first frame")
    h, w = frame.shape[:2]
    out = output_dir("surveillance")
    (out / "snapshots").mkdir(exist_ok=True)
    writer = video_writer(out / "annotated.mp4", fps, (w, h))
    detector = MotionDetector(min_area=min_area)
    heat = np.zeros((h, w), np.float32)

    events: list[Event] = []
    current: Event | None = None
    streak = quiet = 0
    i = 0
    while ok:
        i += 1
        boxes, mask = detector(frame)
        if i <= warmup:            # let the background model learn the empty scene first
            boxes = []
        moving_area = int(sum(bw * bh for _, _, bw, bh in boxes))
        heat += mask.astype(np.float32) / 255.0 if i > warmup else 0

        if boxes:
            streak, quiet = streak + 1, 0
        else:
            streak, quiet = 0, quiet + 1
        if current is None and streak >= start_after:
            current = Event(len(events) + 1, i - start_after + 1)
            events.append(current)
        if current is not None:
            if moving_area > current.peak_area:
                current.peak_area, current.peak_objects = moving_area, len(boxes)
                current.snapshot = frame.copy()
                for x, y, bw, bh in boxes:
                    cv2.rectangle(current.snapshot, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            if quiet >= cooldown:
                current.end_frame = i - cooldown
                current = None

        vis = frame.copy()
        for x, y, bw, bh in boxes:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        status = "LEARNING" if i <= warmup else ("MOTION" if current else "idle")
        colour = (0, 165, 255) if status == "LEARNING" else ((0, 0, 255) if current else (0, 200, 0))
        cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
        cv2.putText(vis, f"{status}  objects: {len(boxes)}  events: {len(events)}  t={i / fps:6.1f}s",
                    (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        writer.write(vis)
        show_frame("surveillance (q to quit)", vis, i, save_every=200)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()

    if current is not None:
        current.end_frame = i
    cap.release()
    writer.release()
    close()

    # outputs
    with open(out / "events.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["event", "start_frame", "end_frame", "start_s", "duration_s", "peak_objects", "peak_area_px"])
        for e in events:
            wr.writerow([e.index, e.start_frame, e.end_frame, f"{e.start_frame / fps:.1f}",
                         f"{(e.end_frame - e.start_frame + 1) / fps:.1f}", e.peak_objects, e.peak_area])
            if e.snapshot is not None:
                cv2.imwrite(str(out / "snapshots" / f"event_{e.index:02d}.jpg"), e.snapshot)
    if heat.max() > 0:
        norm = cv2.normalize(np.sqrt(heat), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap = cv2.addWeighted(frame if frame is not None else np.zeros((h, w, 3), np.uint8), 0.45,
                                  cv2.applyColorMap(norm, cv2.COLORMAP_JET), 0.55, 0)
        cv2.imwrite(str(out / "heatmap.png"), heatmap)

    print(f"processed {i} frames ({i / fps:.1f} s of video) -> {out}")
    print(f"{len(events)} motion event(s):")
    for e in events:
        print(f"  #{e.index}: frames {e.start_frame}-{e.end_frame} "
              f"({(e.end_frame - e.start_frame + 1) / fps:.1f} s), up to {e.peak_objects} moving objects")
    return events


def main(argv=None):
    p = argparse.ArgumentParser(description="Background-subtraction motion surveillance")
    p.add_argument("--source", default=None, help="camera index, video file or stream URL")
    p.add_argument("--min-area", type=int, default=400, help="ignore blobs smaller than this (pixels)")
    p.add_argument("--start", type=int, default=3, help="frames of motion needed to open an event")
    p.add_argument("--cooldown", type=int, default=15, help="still frames needed to close an event")
    p.add_argument("--warmup", type=int, default=20, help="frames used only to learn the background")
    p.add_argument("--max-frames", type=int, default=None)
    a = p.parse_args(argv)
    run(a.source, a.min_area, a.start, a.cooldown, a.warmup, a.max_frames or max_frames())


if __name__ == "__main__":
    main()
