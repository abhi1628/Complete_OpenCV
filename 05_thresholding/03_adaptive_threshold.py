"""Adaptive thresholding: a different threshold per neighbourhood - handles uneven lighting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

img = load("sudoku.png", cv2.IMREAD_GRAYSCALE)
img = cv2.medianBlur(img, 5)

_, global_t = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# T(x, y) = mean (or Gaussian-weighted mean) of a blockSize x blockSize window minus C
mean_t = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
gauss_t = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
big_block = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 10)

show("Adaptive threshold", grid([img, global_t, mean_t, gauss_t, big_block],
                                ["input", "global Otsu", "adaptive mean 11/2", "adaptive gaussian 11/2",
                                 "adaptive gaussian 51/10"], cols=3, cell_width=280))
wait(0)
close()
