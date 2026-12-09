"""Single-object trackers from the tracking API: MIL, KCF and CSRT, compared on the same video.

KCF and CSRT come from opencv-contrib-python; the script skips any tracker your build lacks.
Usage: python 06_object_trackers.py [video path]  (select ROI with the mouse in GUI mode)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import cv2

from cv_helpers import close, data_path, is_headless, max_frames, open_video, output_dir, show_frame, wait

FACTORIES = {
    "MIL": lambda: cv2.TrackerMIL_create(),
    "KCF": lambda: cv2.TrackerKCF_create(),
    "CSRT": lambda: cv2.TrackerCSRT_create(),
}
COLORS = {"MIL": (255, 0, 0), "KCF": (0, 255, 255), "CSRT": (0, 255, 0)}

cap = open_video(sys.argv[1] if len(sys.argv) > 1 else data_path("video/vtest.mp4"))
ok, frame = cap.read()
bbox = (497, 156, 32, 73)  # person in the first frame of the sample video
if not is_headless() and len(sys.argv) > 1:
    bbox = cv2.selectROI("select object, then ENTER", frame, False)
    cv2.destroyWindow("select object, then ENTER")

trackers = {}
for name, make in FACTORIES.items():
    try:
        t = make()
        t.init(frame, bbox)
        trackers[name] = t
    except (AttributeError, cv2.error) as exc:
        print(f"skipping {name}: {exc.__class__.__name__}")

timing = {n: 0.0 for n in trackers}
lost = {n: 0 for n in trackers}
limit, i = max_frames(150), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    i += 1
    for name, t in trackers.items():
        start = time.perf_counter()
        found, box = t.update(frame)
        timing[name] += time.perf_counter() - start
        if found:
            x, y, w, h = (int(v) for v in box)
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[name], 2)
            cv2.putText(frame, name, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 2)
        else:
            lost[name] += 1
    show_frame("trackers", frame, i, save_every=50)
    if wait(1) == ord("q") or (limit and i >= limit):
        break
cv2.imwrite(str(output_dir() / "last_frame.png"), frame)
cap.release()
close()
for name in trackers:
    print(f"{name:5s} {1000 * timing[name] / max(i, 1):6.1f} ms/frame, lost in {lost[name]} of {i} frames")
