"""Compare how the same image looks in each colour space, channel by channel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("fruits.jpg")
spaces = {
    "BGR": (None, "B G R"),
    "HSV": (cv2.COLOR_BGR2HSV, "H S V"),
    "HLS": (cv2.COLOR_BGR2HLS, "H L S"),
    "Lab": (cv2.COLOR_BGR2LAB, "L a b"),
    "YCrCb": (cv2.COLOR_BGR2YCrCb, "Y Cr Cb"),
    "Luv": (cv2.COLOR_BGR2LUV, "L u v"),
}
tiles, titles = [], []
for name, (code, chans) in spaces.items():
    conv = img if code is None else cv2.cvtColor(img, code)
    for ch, cname in zip(cv2.split(conv), chans.split()):
        tiles.append(ch)
        titles.append(f"{name}: {cname}")
show("Colour space channels", grid(tiles, titles, cols=3, cell_width=220))
wait(0)
close()
