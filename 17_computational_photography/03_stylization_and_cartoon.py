"""Non-photorealistic rendering: pencil sketch, stylization, detail enhance and a classic cartoon filter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = cv2.resize(load("originals/groot_resized.jpg"), (480, 332))

gray_sketch, colour_sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
styl = cv2.stylization(img, sigma_s=60, sigma_r=0.45)
detail = cv2.detailEnhance(img, sigma_s=10, sigma_r=0.15)
smooth = cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=60, sigma_r=0.4)


def cartoon(image):
    """Bilateral-smoothed colours + adaptive-threshold edges."""
    colour = image
    for _ in range(5):
        colour = cv2.bilateralFilter(colour, 9, 50, 50)
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
    return cv2.bitwise_and(colour, colour, mask=edges)


show("Stylization", grid([img, gray_sketch, colour_sketch, styl, detail, smooth, cartoon(img)],
                         ["original", "pencil (gray)", "pencil (colour)", "stylization", "detailEnhance",
                          "edgePreservingFilter", "cartoon"], cols=4, cell_width=260))
wait(0)
close()
