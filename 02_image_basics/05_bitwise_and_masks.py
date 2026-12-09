"""Bitwise operations and masks: put a logo with a non-rectangular shape on top of a photo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

photo = load("messi5.jpg")
logo = load("opencv-logo.png", cv2.IMREAD_UNCHANGED)
logo = cv2.resize(logo, (90, 120))
lh, lw = logo.shape[:2]

# mask from the alpha channel (255 where the logo is opaque)
mask = (logo[:, :, 3] > 0).astype(np.uint8) * 255
mask_inv = cv2.bitwise_not(mask)

roi = photo[10:10 + lh, 10:10 + lw]
background = cv2.bitwise_and(roi, roi, mask=mask_inv)    # black-out logo area in the ROI
foreground = cv2.bitwise_and(logo[:, :, :3], logo[:, :, :3], mask=mask)
out = photo.copy()
out[10:10 + lh, 10:10 + lw] = cv2.add(background, foreground)

# Truth tables of the four bitwise ops on two shapes
a = np.zeros((200, 200), np.uint8)
b = np.zeros((200, 200), np.uint8)
cv2.rectangle(a, (25, 25), (175, 175), 255, -1)
cv2.circle(b, (100, 100), 95, 255, -1)

show("Bitwise", grid([a, b, cv2.bitwise_and(a, b), cv2.bitwise_or(a, b), cv2.bitwise_xor(a, b), cv2.bitwise_not(a),
                      mask, background, out],
                     ["A", "B", "A AND B", "A OR B", "A XOR B", "NOT A", "logo mask", "ROI w/o logo", "result"],
                     cols=3, cell_width=240))
wait(0)
close()
