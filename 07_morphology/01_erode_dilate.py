"""Erosion shrinks white regions, dilation grows them. Both work on binary or gray images."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, show, wait

img = np.zeros((200, 300), np.uint8)
cv2.putText(img, "Morph", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 12)
kernel = np.ones((5, 5), np.uint8)

eroded = cv2.erode(img, kernel, iterations=1)    # pixel = min over kernel window
dilated = cv2.dilate(img, kernel, iterations=1)  # pixel = max over kernel window
eroded3 = cv2.erode(img, kernel, iterations=3)
print("white pixels: original", cv2.countNonZero(img), "eroded", cv2.countNonZero(eroded),
      "dilated", cv2.countNonZero(dilated))
show("Erode and dilate", grid([img, eroded, eroded3, dilated],
                              ["original", "erode 5x5", "erode x3", "dilate 5x5"], cols=2, cell_width=300))
wait(0)
close()
