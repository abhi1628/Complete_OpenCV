"""Convert BGR to HSV (Hue, Saturation, Value).

Original: color_2_hsv.py
Fixes: Windows path to groot_resized.jpg; added destroyAllWindows; imshow() always assumes BGR,
so the converted image is shown with false colours - the individual channels are now shown too,
which is what actually carries the information.
For 8-bit images OpenCV stores H in 0..179 (degrees / 2) and S, V in 0..255.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv

from cv_helpers import close, grid, load, show, wait

org_img = load("originals/groot_resized.jpg")
conv_img = cv.cvtColor(org_img, cv.COLOR_BGR2HSV)
c0, c1, c2 = cv.split(conv_img)
names = "H (0-179),S,V".split(",")

show("HSV Image", grid([org_img, conv_img, c0, c1, c2],
                ["Original (BGR)", "HSV Image shown as BGR (false colours)"] + names, cols=5, cell_width=260))
print("HSV Image value at centre:", conv_img[conv_img.shape[0] // 2, conv_img.shape[1] // 2])
wait(0)
close()
