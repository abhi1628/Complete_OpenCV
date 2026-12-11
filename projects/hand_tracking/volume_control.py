"""Control the volume with a pinch: the distance between thumb and index fingertips sets the level.

Rebuilt from Hand-Tracker/VolumeHandControl.py. The original only ran on Windows (pycaw) and set
the volume in decibels, so the bar felt non-linear. Now:
  * on Windows with `pip install pycaw` the system volume is changed (as a 0-100 % scalar)
  * everywhere else the level is shown on screen only (and printed), so the script still runs
  * the pinch distance is divided by the palm size, so moving closer to the camera does not
    change the volume; the level is smoothed and snapped to 5 % steps
  * closing the pinch for a moment (< 15 %) is drawn as a "click"

Usage
  python volume_control.py                 # webcam, else data/video/hands.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import FPS, HANDS_VIDEO, close, is_live, max_frames, open_video, output_dir, show_frame, \
    video_writer, wait
from cv_landmarks import HandLandmarker, draw_hand


class SystemVolume:
    """Windows master volume via pycaw; a no-op stand-in elsewhere."""

    def __init__(self):
        self.endpoint = None
        try:
            from ctypes import POINTER, cast

            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            interface = AudioUtilities.GetSpeakers().Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self.endpoint = cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:  # not Windows, pycaw missing, no audio device
            self.endpoint = None

    @property
    def available(self) -> bool:
        return self.endpoint is not None

    def set(self, level: float) -> None:
        if self.endpoint is not None:
            self.endpoint.SetMasterVolumeLevelScalar(float(level), None)


def pinch_ratio(hand) -> float:
    p = hand.landmarks
    pinch = np.linalg.norm(p[4] - p[8])
    palm = np.linalg.norm(p[0] - p[9])   # wrist to middle-finger base
    return float(pinch / max(palm, 1e-6))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    a = p.parse_args(argv)
    tracker = HandLandmarker(max_hands=1)
    volume = SystemVolume()
    print("system volume control:", "pycaw (Windows)" if volume.available else "not available, on-screen only")

    cap = open_video(a.source, fallback=HANDS_VIDEO)
    mirror = is_live(cap)
    ok, frame = cap.read()
    writer = video_writer(output_dir("volume_control") / "volume.mp4", cap.get(cv2.CAP_PROP_FPS) or 15,
                          (frame.shape[1], frame.shape[0]))
    level, fps, levels = 0.5, FPS(), []
    limit, i = max_frames(), 0
    while ok:
        i += 1
        if mirror:
            frame = cv2.flip(frame, 1)
        hands = tracker.detect(frame)
        if hands:
            hand = hands[0]
            draw_hand(frame, hand, label=False)
            r = pinch_ratio(hand)
            target = float(np.interp(r, [0.25, 1.4], [0.0, 1.0]))   # pinch range -> 0..100 %
            level = 0.7 * level + 0.3 * target                       # smoothing
            level = round(level * 20) / 20                           # 5 % steps
            volume.set(level)
            (x1, y1), (x2, y2) = hand.landmarks[4].astype(int), hand.landmarks[8].astype(int)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 3)
            for pt in ((x1, y1), (x2, y2)):
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 12, (255, 0, 255), cv2.FILLED)
            cv2.circle(frame, (int(cx), int(cy)), 12, (0, 255, 0) if r < 0.15 else (0, 255, 255), cv2.FILLED)
        levels.append(level)
        # volume bar
        h = frame.shape[0]
        top = int(np.interp(level, [0, 1], [h - 60, 150]))
        cv2.rectangle(frame, (40, 150), (75, h - 60), (255, 0, 0), 3)
        cv2.rectangle(frame, (40, top), (75, h - 60), (255, 0, 0), cv2.FILLED)
        cv2.putText(frame, f"{int(level * 100)} %", (30, h - 25), cv2.FONT_HERSHEY_COMPLEX, 0.9, (255, 0, 0), 2)
        cv2.putText(frame, f"FPS {fps.tick():.0f}", (frame.shape[1] - 130, 35), cv2.FONT_HERSHEY_PLAIN, 2,
                    (255, 0, 0), 2)
        writer.write(frame)
        show_frame("volume control (q to quit)", frame, i, save_every=30)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    print(f"{i} frames, volume ranged {min(levels) * 100:.0f}-{max(levels) * 100:.0f} %")


if __name__ == "__main__":
    main()
