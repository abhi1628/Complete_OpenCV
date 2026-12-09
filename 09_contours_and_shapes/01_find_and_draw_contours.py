"""Find contours on a binary image and draw them; retrieval modes and approximation methods."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("pic3.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Contours are found on WHITE objects on a BLACK background
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

ext, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
all_c, hier = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
none_c, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
print(f"external contours: {len(ext)}, all (tree): {len(all_c)}")
print("points stored, NONE vs SIMPLE:", sum(len(c) for c in none_c), "vs", sum(len(c) for c in ext))

draw_ext = img.copy()
cv2.drawContours(draw_ext, ext, -1, (0, 0, 255), 2)   # -1 = all contours
draw_all = img.copy()
for i, c in enumerate(all_c):
    color = (0, 200, 0) if hier[0][i][3] == -1 else (255, 0, 0)  # parent == -1 -> outer
    cv2.drawContours(draw_all, [c], -1, color, 2)
pts = img.copy()
for c in ext:
    for p in c[:, 0]:
        cv2.circle(pts, tuple(int(v) for v in p), 3, (0, 0, 255), -1)

titles = ["binary", "RETR_EXTERNAL", "RETR_TREE (outer green, inner blue)", "CHAIN_APPROX_SIMPLE points"]
show("Contours", grid([binary, draw_ext, draw_all, pts], titles, cols=2, cell_width=380))
wait(0)
close()
