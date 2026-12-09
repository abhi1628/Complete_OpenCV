"""Border types used by copyMakeBorder - the same modes filters use at image edges."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = cv2.resize(load("opencv-logo.png"), (150, 200))
modes = {
    "CONSTANT": cv2.BORDER_CONSTANT,
    "REPLICATE": cv2.BORDER_REPLICATE,
    "REFLECT": cv2.BORDER_REFLECT,
    "REFLECT_101 (default)": cv2.BORDER_REFLECT_101,
    "WRAP": cv2.BORDER_WRAP,
}
imgs, names = [img], ["original"]
for name, mode in modes.items():
    imgs.append(cv2.copyMakeBorder(img, 40, 40, 40, 40, mode, value=(255, 0, 0)))
    names.append(name)
show("Borders", grid(imgs, names, cols=3, cell_width=230))
wait(0)
close()
