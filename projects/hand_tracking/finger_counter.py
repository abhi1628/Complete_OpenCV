"""Count raised fingers (0-5) on each hand and show the matching picture.

Rebuilt from Hand-Tracker/FingerCountingProject.py. Differences from the original:
  * finger state comes from distances to the wrist, so it works with the hand tilted or upside down
    (the original compared y coordinates, which only works for an upright hand)
  * the thumb test works for left and right hands (the original assumed a right hand)
  * the count is smoothed over a few frames so the number does not flicker
  * zero fingers shows the fist picture (the original indexed overlaylist[-1] by accident)

Usage
  python finger_counter.py                       # webcam, else data/video/hands.mp4
  python finger_counter.py --image data/hands/victory.jpg
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from cv_helpers import DATA, FPS, HANDS_VIDEO, close, is_live, max_frames, open_video, output_dir, show, \
    show_frame, video_writer, wait
from cv_landmarks import FINGER_NAMES, FINGER_TIPS, HandLandmarker, draw_hand

# data/hands/finger_icons/1.jpg .. 5.jpg show 1-5 fingers, 6.jpg a fist
ICONS = {n: cv2.imread(str(DATA / "hands" / "finger_icons" / f"{n if n else 6}.jpg")) for n in range(6)}


def draw_count(img, total, hands):
    icon = cv2.resize(ICONS[min(total, 5)], (150, 150))
    img[0:150, 0:150] = icon
    h = img.shape[0]
    cv2.rectangle(img, (10, h - 170), (150, h - 20), (0, 255, 0), cv2.FILLED)
    cv2.putText(img, str(total), (30 if total < 10 else 15, h - 45), cv2.FONT_HERSHEY_PLAIN, 8, (255, 0, 0), 8)
    for hand in hands:
        draw_hand(img, hand)
        up = hand.fingers_up()
        for tip, is_up in zip(FINGER_TIPS, up):
            x, y = hand.landmarks[tip].astype(int)
            cv2.circle(img, (int(x), int(y)), 9, (0, 255, 0) if is_up else (0, 0, 255), 2)
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    p.add_argument("--image", type=Path)
    a = p.parse_args(argv)
    tracker = HandLandmarker(max_hands=2)

    if a.image:
        img = cv2.imread(str(a.image))
        hands = tracker.detect(img)
        total = sum(h.count_fingers() for h in hands)
        for h in hands:
            up = [n for n, u in zip(FINGER_NAMES, h.fingers_up()) if u]
            print(f"{h.handedness} hand: {h.count_fingers()} fingers up {up}")
        print("total:", total)
        show("finger count", draw_count(img, total, hands))
        wait(0)
        close()
        return

    cap = open_video(a.source, fallback=HANDS_VIDEO)
    mirror = is_live(cap)
    ok, frame = cap.read()
    writer = video_writer(output_dir("finger_counter") / "finger_count.mp4", cap.get(cv2.CAP_PROP_FPS) or 15,
                          (frame.shape[1], frame.shape[0]))
    recent = deque(maxlen=5)   # majority vote over the last 5 frames
    fps = FPS()
    history = []
    limit, i = max_frames(), 0
    while ok:
        i += 1
        if mirror:
            frame = cv2.flip(frame, 1)
        hands = tracker.detect(frame)
        recent.append(sum(h.count_fingers() for h in hands))
        total = Counter(recent).most_common(1)[0][0]
        history.append(total)
        out = draw_count(frame, total, hands)
        cv2.putText(out, f"FPS {fps.tick():.0f}", (out.shape[1] - 130, 35), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        writer.write(out)
        show_frame("finger counter (q to quit)", out, i, save_every=30)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
        ok, frame = cap.read()
    writer.release()
    cap.release()
    close()
    # summary: the sequence of counts, collapsed into runs
    runs = []
    for c in history:
        if not runs or runs[-1][0] != c:
            runs.append([c, 0])
        runs[-1][1] += 1
    print("counts over time (value x frames):", ", ".join(f"{c}x{n}" for c, n in runs))


if __name__ == "__main__":
    main()
