"""Fourier transform with cv2.dft: magnitude spectrum, low-pass and high-pass filtering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("building.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)
rows, cols = img.shape

dft = cv2.dft(img, flags=cv2.DFT_COMPLEX_OUTPUT)
shift = np.fft.fftshift(dft, axes=(0, 1))            # move the zero frequency to the centre
magnitude = 20 * np.log(cv2.magnitude(shift[:, :, 0], shift[:, :, 1]) + 1)

cy, cx = rows // 2, cols // 2
yy, xx = np.ogrid[:rows, :cols]
radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)


def apply(mask):
    filtered = shift * mask[:, :, None]
    back = cv2.idft(np.fft.ifftshift(filtered, axes=(0, 1)), flags=cv2.DFT_SCALE)
    return cv2.magnitude(back[:, :, 0], back[:, :, 1])


low = apply((radius < 30).astype(np.float32))          # keeps smooth shapes -> blur
high = apply((radius > 30).astype(np.float32))         # keeps edges/texture
gauss_low = apply(np.exp(-(radius ** 2) / (2 * 30 ** 2)).astype(np.float32))  # no ringing

show("Frequency domain", grid([img, magnitude, low, gauss_low, high],
                              ["input", "log magnitude", "ideal low-pass r=30 (ringing)", "Gaussian low-pass",
                               "high-pass r=30"], cols=3, cell_width=280))
wait(0)
close()
