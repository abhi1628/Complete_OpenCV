"""GrabCut: graph-cut foreground extraction initialised from a rectangle around the object."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("messi5.jpg")
mask = np.zeros(img.shape[:2], np.uint8)
rect = (50, 10, 330, 330)  # x, y, w, h around the player
bgd_model = np.zeros((1, 65), np.float64)  # internal GMM state
fgd_model = np.zeros((1, 65), np.float64)
cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

# mask values: 0 = sure BG, 1 = sure FG, 2 = probable BG, 3 = probable FG
fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
cut = cv2.bitwise_and(img, img, mask=fg)
print(f"foreground: {np.mean(fg > 0):.1%} of pixels")

boxed = img.copy()
cv2.rectangle(boxed, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]), (0, 255, 0), 2)
show("GrabCut", grid([boxed, fg, cut], ["init rectangle", "mask", "foreground"], cols=3, cell_width=300))
wait(0)
close()
