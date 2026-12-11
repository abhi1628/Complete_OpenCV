"""Track hands live: 21 landmarks per hand, left/right labels and FPS.

Merges the old Hand-Tracker (HandTrackingMin.py, HandTrackGame.py, HandTrackingModule.py) and
LeftHand_RightHand_Detector (LHRHD.py) repositories, rebuilt on cv2.dnn so no mediapipe install is needed.

Usage
  python track_hands.py              # webcam (mirrored like a selfie), else data/video/hands.mp4
  python track_hands.py --source clip.mp4 --max-hands 1
  python track_hands.py --image data/hands/left_hands.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from cv_helpers import FPS, HANDS_VIDEO, close, is_live, max_frames, open_video, output_dir, show, show_frame, \
    video_writer, wait
from cv_landmarks import FINGER_TIPS, HandLandmarker, draw_hand


def annotate(img, hands, fps=None):
    for hand in hands:
        draw_hand(img, hand, (0, 200, 0) if hand.handedness == "Right" else (255, 120, 0))
        wx, wy = hand.landmarks[0].astype(int)
        cv2.circle(img, (int(wx), int(wy)), 12, (255, 0, 255), cv2.FILLED)   # wrist, as in HandTrackingMin.py
    # the LHRHD banner: which hands are in view
    labels = sorted(h.handedness for h in hands)
    banner = "Both Hands" if len(set(labels)) == 2 else (f"{labels[0]} Hand" if labels else "No hand")
    cv2.putText(img, banner, (10, 35), cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 255, 0), 2)
    if fps is not None:
        cv2.putText(img, f"FPS {fps:.0f}", (img.shape[1] - 130, 35), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    p.add_argument("--image", type=Path, help="run on a single image instead")
    p.add_argument("--max-hands", type=int, default=2)
    a = p.parse_args(argv)
    tracker = HandLandmarker(max_hands=a.max_hands)

    if a.image:
        img = cv2.imread(str(a.image))
        hands = tracker.detect(img)
        for h in hands:
            tip = h.landmarks[FINGER_TIPS[1]].astype(int)
            print(f"{h.handedness} hand (p={h.presence:.2f}), index fingertip at {tuple(int(v) for v in tip)}")
        show("hands", annotate(img, hands))
        wait(0)
        close()
        return

    cap = open_video(a.source, fallback=HANDS_VIDEO)
    mirror = is_live(cap)
    fps = FPS()
    ok, frame = cap.read()
    writer = video_writer(output_dir("track_hands") / "hands_tracked.mp4", cap.get(cv2.CAP_PROP_FPS) or 15,
                          (frame.shape[1], frame.shape[0]))
    counts = {"Left": 0, "Right": 0}
    limit, i = max_frames(), 0
    while ok:
        i += 1
        if mirror:
            frame = cv2.flip(frame, 1)  # selfie view, so the Left/Right labels match the user's hands
        hands = tracker.detect(frame)
        for h in hands:
            counts[h.handedness] += 1
        out = annotate(frame, hands, fps.tick())
        writer.write(out)
        show_frame("hand tracking (q to quit)", out, i, save_every=30)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    print(f"{i} frames: left hand seen in {counts['Left']}, right hand in {counts['Right']} "
          f"(average {fps.value:.0f} FPS)")


if __name__ == "__main__":
    main()
