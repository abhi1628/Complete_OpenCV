"""Turn LEDs on with your fingers: hold up N fingers and the first N of five LEDs light up.

Rebuilt from LED_Control_Arduino_with_Python. Two output backends:
  * Arduino  - five LEDs on pins 13, 12, 11, 10, 9 driven over Firmata (`--port COM3` or `/dev/ttyACM0`)
  * simulated - the LEDs are drawn on the video; used automatically when no board is connected,
                so the project runs on any machine (and headless on data/video/hands.mp4)

Usage
  python led_control.py                         # webcam + simulated LEDs (sample clip if no webcam)
  python led_control.py --port COM3             # real Arduino running StandardFirmata
  python led_control.py --source clip.mp4 --stable 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from cv_helpers import FPS, HANDS_VIDEO, close, is_live, max_frames, open_video, output_dir, show_frame, \
    video_writer, wait
from cv_landmarks import HandLandmarker, draw_hand

LED_PINS = [13, 12, 11, 10, 9]


class SimulatedLEDs:
    """Draws five LEDs on the frame; also the fallback when no Arduino is found."""

    name = "simulated"

    def __init__(self, n: int = 5):
        self.state = [False] * n

    def show(self, count: int) -> None:
        self.state = [i < count for i in range(len(self.state))]

    def draw(self, img):
        h, w = img.shape[:2]
        x0 = w - 5 * 50 - 20
        cv2.rectangle(img, (x0 - 15, h - 85), (w - 10, h - 15), (40, 40, 40), cv2.FILLED)
        for i, on in enumerate(self.state):
            c = (x0 + 25 + i * 50, h - 50)
            if on:
                cv2.circle(img, c, 24, (0, 0, 120), cv2.FILLED)       # glow
                cv2.circle(img, c, 17, (60, 60, 255), cv2.FILLED)
                cv2.circle(img, (c[0] - 5, c[1] - 5), 5, (200, 200, 255), cv2.FILLED)
            else:
                cv2.circle(img, c, 17, (70, 70, 90), cv2.FILLED)
            cv2.putText(img, str(LED_PINS[i]), (c[0] - 9, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return img

    def close(self) -> None:
        pass


class ArduinoLEDs(SimulatedLEDs):
    """Five LEDs on an Arduino running the StandardFirmata sketch (see README)."""

    name = "arduino"

    def __init__(self, port: str):
        super().__init__()
        try:
            import pyfirmata2 as pyfirmata  # maintained fork; works on Python 3.11+
        except ImportError:
            import pyfirmata  # original package (breaks on Python >= 3.11: inspect.getargspec was removed)
        self.board = pyfirmata.Arduino(port)
        self.pins = [self.board.get_pin(f"d:{p}:o") for p in LED_PINS]

    def show(self, count: int) -> None:
        super().show(count)
        for pin, on in zip(self.pins, self.state):
            pin.write(1 if on else 0)

    def close(self) -> None:
        self.show(0)
        self.board.exit()


def connect(port: str | None):
    if port:
        try:
            leds = ArduinoLEDs(port)
            print(f"connected to Arduino on {port}")
            return leds
        except Exception as exc:  # missing package, wrong port, no permission ...
            print(f"[info] Arduino not available on {port} ({exc.__class__.__name__}: {exc}); simulating the LEDs")
    return SimulatedLEDs()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file")
    p.add_argument("--port", help="serial port of the Arduino, e.g. COM3 or /dev/ttyACM0")
    p.add_argument("--stable", type=int, default=4, help="frames a new count must persist before LEDs change")
    a = p.parse_args(argv)

    leds = connect(a.port)
    tracker = HandLandmarker(max_hands=1)
    cap = open_video(a.source, fallback=HANDS_VIDEO)
    mirror = is_live(cap)
    ok, frame = cap.read()
    writer = video_writer(output_dir("led_control") / "led_control.mp4", cap.get(cv2.CAP_PROP_FPS) or 15,
                          (frame.shape[1], frame.shape[0]))
    shown, candidate, streak, changes = 0, 0, 0, []
    fps = FPS()
    limit, i = max_frames(), 0
    try:
        while ok:
            i += 1
            if mirror:
                frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame)
            count = hands[0].count_fingers() if hands else 0
            # debounce: only switch LEDs when the new count is seen for `stable` frames in a row
            streak = streak + 1 if count == candidate else 1
            candidate = count
            if candidate != shown and streak >= a.stable:
                shown = candidate
                leds.show(shown)
                changes.append((i, shown))
            for h in hands:
                draw_hand(frame, h)
            cv2.rectangle(frame, (20, 20), (170, 220), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, str(shown), (45, 160), cv2.FONT_HERSHEY_PLAIN, 10, (255, 0, 0), 15)
            cv2.putText(frame, "LED", (53, 205), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 5)
            cv2.putText(frame, f"{leds.name}  FPS {fps.tick():.0f}", (190, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            leds.draw(frame)
            writer.write(frame)
            show_frame("gesture LED control (q to quit)", frame, i, save_every=30)
            if wait(1) == ord("q") or (limit and i >= limit):
                break
            ok, frame = cap.read()
    finally:
        leds.close()
        writer.release()
        cap.release()
        close()
    print(f"{i} frames; LED changes (frame -> LEDs on): " + ", ".join(f"{f}->{n}" for f, n in changes))


if __name__ == "__main__":
    main()
