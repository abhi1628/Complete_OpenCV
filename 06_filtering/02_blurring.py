"""Smoothing filters: averaging, Gaussian, median and bilateral (edge-preserving)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("home.jpg")
avg = cv2.blur(img, (7, 7))                     # mean of the window
gauss = cv2.GaussianBlur(img, (7, 7), 0)        # sigma 0 -> computed from kernel size
median = cv2.medianBlur(img, 7)                 # median of the window - great for salt & pepper
bilateral = cv2.bilateralFilter(img, 9, 75, 75)  # spatial AND intensity weights -> keeps edges
box = cv2.boxFilter(img, -1, (7, 7), normalize=True)
print("Gaussian kernel 7x1:", cv2.getGaussianKernel(7, 0).ravel().round(3))
show("Blurring", grid([img, avg, gauss, median, bilateral, box],
                      ["original", "blur 7x7", "GaussianBlur 7x7", "medianBlur 7", "bilateral 9/75/75", "boxFilter"],
                      cols=3, cell_width=300))
wait(0)
close()
