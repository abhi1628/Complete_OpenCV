"""Read an image from disk and display it.

Original: reading_image.py
Fixes: hard-coded Windows path replaced with the repo's data folder; imread() result is
checked (it returns None instead of raising); window is closed at the end.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from platform import python_version

import cv2

from cv_helpers import close, data_path, show, wait

# checking python and opencv versions
print("Python :", python_version())
print("OpenCV :", cv2.__version__)

# read the image (flags: IMREAD_COLOR = BGR 3-channel, IMREAD_GRAYSCALE, IMREAD_UNCHANGED keeps alpha)
path = data_path("originals/lenna.jpg")
im = cv2.imread(str(path))
if im is None:
    raise FileNotFoundError(path)

print("shape (rows, cols, channels):", im.shape, "| dtype:", im.dtype)

# display the image and hold the window until any key is pressed
show("Displayed Window", im)
wait(0)  # waitKey(0) waits forever; waitKey(30) waits 30 ms
close()
