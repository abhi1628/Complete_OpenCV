"""Split an image into its B, G, R channels and merge them back.

Original: color_2_channels.py
Fixes: Windows path; cv.waitKey(0) had no destroyAllWindows; each channel is a single-channel
gray image, so it looks gray - added a coloured view of each channel to make that clear.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv
import numpy as np

from cv_helpers import close, grid, load, show, wait

org_img = load("originals/lenna.jpg")
b, g, r = cv.split(org_img)  # same as org_img[:, :, 0], [:, :, 1], [:, :, 2] (split copies)

# merged image
merge_img = cv.merge([b, g, r])
print("merge == original:", np.array_equal(merge_img, org_img))

# each channel shown in its own colour by zeroing the other two
zeros = np.zeros_like(b)
blue_c = cv.merge([b, zeros, zeros])
green_c = cv.merge([zeros, g, zeros])
red_c = cv.merge([zeros, zeros, r])

# swapping channels changes colours
swapped = cv.merge([r, g, b])

show("Channels", grid([org_img, b, g, r, blue_c, green_c, red_c, swapped, merge_img],
                      ["Original", "Blue (gray)", "Green (gray)", "Red (gray)",
                       "Blue only", "Green only", "Red only", "R and B swapped", "Merged"], cols=3, cell_width=240))
wait(0)
close()
