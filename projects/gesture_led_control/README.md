# Gesture LED control

Hold up N fingers and the first N of five LEDs light up. Rebuilt from
**LED_Control_Arduino_with_Python**.

![LED control](../../docs/images/gesture_led.jpg)

```bash
python led_control.py                     # simulated LEDs on screen (webcam or sample clip)
python led_control.py --port COM3         # real LEDs, Windows
python led_control.py --port /dev/ttyACM0 # real LEDs, Linux (macOS: /dev/cu.usbmodem...)
```

Without `--port`, or if the board cannot be opened, the LEDs are drawn on the video instead, so the
project runs on any machine. The video is saved to `outputs/led_control/led_control.mp4`.

## Hardware

- Arduino Uno (or any Firmata-capable board), five LEDs, five 220 ohm resistors
- LED anodes on digital pins **13, 12, 11, 10, 9** through the resistors, cathodes to GND

Upload the Firmata sketch once from the Arduino IDE:

1. File > Examples > Firmata > **StandardFirmata** (the plain one, not the variants)
2. Select your board and port under Tools
3. Upload

Then install the Python side: `pip install pyfirmata2`. The original `pyfirmata` package still works
on Python 3.10, but it fails to import on 3.11+ because it uses `inspect.getargspec`, which was removed.

## How it works

Finger counting is the same as in [hand_tracking](../hand_tracking/README.md). Two things matter
when the output is physical:

- **Debouncing.** A new count has to be seen for `--stable` frames in a row (default 4) before the
  LEDs change, so a finger passing through the half-way position does not make them flicker.
- **Fail safe.** The board is opened only when asked for, and the LEDs are switched off on exit,
  including after Ctrl+C.

`original/` keeps ArduinoConnection.py and FingerCounting.py as they were. ArduinoConnection.py
opened COM3 as soon as it was imported (so the script crashed without a board) and its `ledLight`
method had no `self`; both are fixed in `led_control.py`.
