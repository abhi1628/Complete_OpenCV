"""Histogram equalisation (global) vs CLAHE (local, contrast-limited); colour images via the L channel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, load, show, wait

gray = load("originals/scrappers.jpg", cv2.IMREAD_GRAYSCALE)
gray = cv2.convertScaleAbs(gray, alpha=0.5, beta=40)  # simulate a low-contrast photo

eq = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
cl = clahe.apply(gray)
print("std dev (contrast)  input:", round(float(gray.std()), 1), " equalised:", round(float(eq.std()), 1),
      " CLAHE:", round(float(cl.std()), 1))

# Colour: equalise only lightness, never the B, G, R channels separately (that shifts colours)
color = cv2.convertScaleAbs(load("originals/scrappers.jpg"), alpha=0.5, beta=40)
lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
lab[:, :, 0] = clahe.apply(lab[:, :, 0])
color_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
b, g, r = cv2.split(color)
wrong = cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])

show("Equalisation", grid([gray, eq, cl, color, wrong, color_clahe],
                          ["low contrast", "equalizeHist", "CLAHE 2.0 8x8", "colour input", "per-channel eq (wrong)",
                           "CLAHE on L (right)"], cols=3, cell_width=300))
wait(0)
close()
