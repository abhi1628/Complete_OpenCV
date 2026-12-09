"""Use long, thin structuring elements to pull out horizontal and vertical lines (tables, staves)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

src = load("notes.png", cv2.IMREAD_GRAYSCALE)
bw = cv2.adaptiveThreshold(cv2.bitwise_not(src), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)

h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bw.shape[1] // 30, 1))
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bw.shape[0] // 30))
horizontal = cv2.dilate(cv2.erode(bw, h_kernel), h_kernel)  # opening with a horizontal line
vertical = cv2.dilate(cv2.erode(bw, v_kernel), v_kernel)    # keeps notes' stems and bar lines

notes_only = cv2.bitwise_and(bw, cv2.bitwise_not(horizontal))
notes_only = cv2.morphologyEx(notes_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

show("Line extraction", grid([src, bw, horizontal, vertical, notes_only],
                             ["input", "binary", "horizontal lines", "vertical lines", "staff lines removed"],
                             cols=2, cell_width=420))
wait(0)
close()
