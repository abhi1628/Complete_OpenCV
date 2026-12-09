"""Automatic global thresholds: Otsu (bimodal histograms) and Triangle (one dominant peak)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("pic1.png", cv2.IMREAD_GRAYSCALE)
noisy = np.clip(img.astype(np.int16) + np.random.default_rng(0).normal(0, 25, img.shape), 0, 255).astype(np.uint8)

_, fixed = cv2.threshold(noisy, 127, 255, cv2.THRESH_BINARY)
t_otsu, otsu = cv2.threshold(noisy, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
blur = cv2.GaussianBlur(noisy, (5, 5), 0)
t_otsu_b, otsu_blur = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
t_tri, tri = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)


def otsu_by_hand(gray):
    """Otsu picks T that maximises between-class variance w0*w1*(mu0-mu1)^2."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sigma_b))


print(f"Otsu (noisy) T={t_otsu:.0f}, Otsu (blurred) T={t_otsu_b:.0f}, Triangle T={t_tri:.0f}")
print("Otsu re-implemented in NumPy:", otsu_by_hand(blur))
show("Otsu and Triangle", grid([noisy, fixed, otsu, otsu_blur, tri],
                               ["noisy input", "fixed T=127", f"Otsu T={t_otsu:.0f}", f"blur + Otsu T={t_otsu_b:.0f}",
                                f"Triangle T={t_tri:.0f}"], cols=3, cell_width=260))
wait(0)
close()
