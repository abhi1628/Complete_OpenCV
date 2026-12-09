"""Convert BGR to YCrCb (luma + two chroma channels, used by JPEG and video).

Original: color_2_ycbcr.py
Fixes: Windows path to groot_resized.jpg; added destroyAllWindows; imshow() always assumes BGR,
so the converted image is shown with false colours - the individual channels are now shown too,
which is what actually carries the information.
Note the channel order is Y, Cr, Cb (not Y, Cb, Cr as the original file name suggested).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv

from cv_helpers import close, grid, load, show, wait

org_img = load("originals/groot_resized.jpg")
conv_img = cv.cvtColor(org_img, cv.COLOR_BGR2YCrCb)
c0, c1, c2 = cv.split(conv_img)
names = "Y (luma),Cr (red diff),Cb (blue diff)".split(",")

show("YCrCb Image", grid([org_img, conv_img, c0, c1, c2],
                ["Original (BGR)", "YCrCb Image shown as BGR (false colours)"] + names, cols=5, cell_width=260))
print("YCrCb Image value at centre:", conv_img[conv_img.shape[0] // 2, conv_img.shape[1] // 2])
wait(0)
close()
