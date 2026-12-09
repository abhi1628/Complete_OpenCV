"""Convert a colour image to grayscale - two methods.

Original: color_2_gray.py
Fixes: Windows paths; gray_img (method 1) was computed but never shown, the window labelled
"Grayscale Image" showed method 2 - both are shown now and compared; added destroyAllWindows.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv
import numpy as np

from cv_helpers import close, data_path, grid, load, show, wait

org_img = load("originals/groot_resized.jpg")
print(org_img.shape)
gray_img = cv.cvtColor(org_img, cv.COLOR_BGR2GRAY)  # Method 1: Y = 0.299 R + 0.587 G + 0.114 B
print(gray_img.shape)

gray_img_2 = cv.imread(str(data_path("originals/groot_resized.jpg")), cv.IMREAD_GRAYSCALE)  # Method 2 (flag 0)

# The JPEG decoder may convert slightly differently from cvtColor
diff = cv.absdiff(gray_img, gray_img_2)
print("max difference between methods:", int(diff.max()))

# A plain average of channels is NOT the same as luminance-weighted gray
avg = org_img.mean(axis=2).astype(np.uint8)

show("Grayscale", grid([org_img, gray_img, gray_img_2, avg],
                       ["Original", "cvtColor BGR2GRAY", "imread flag 0", "plain channel mean"],
                       cols=4, cell_width=260))
wait(0)
close()
