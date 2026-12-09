"""Access pixels, regions of interest (ROI) and copy a patch to another place."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("messi5.jpg")
print("pixel [100, 100] BGR:", img[100, 100], "| blue only:", img[100, 100, 0])

# item access via NumPy is fastest for single values
img[10, 10] = (255, 255, 255)

# ROI = slicing [y1:y2, x1:x2]
ball = img[280:340, 330:390].copy()
moved = img.copy()
moved[273:333, 100:160] = ball  # paste the ball somewhere else (same size required)

# Highlight the ROI
marked = img.copy()
cv2.rectangle(marked, (330, 280), (390, 340), (0, 255, 0), 2)

show("Pixels and ROI", grid([marked, ball, moved], ["ROI marked", "ROI (ball)", "ROI pasted"], cols=3))
wait(0)
close()
