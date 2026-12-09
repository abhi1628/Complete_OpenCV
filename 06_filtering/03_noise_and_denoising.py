"""Add Gaussian and salt-and-pepper noise, then remove it; measure PSNR for each filter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

rng = np.random.default_rng(42)
img = load("baboon.jpg")[100:400, 100:400]

gauss_noisy = np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)
sp_noisy = img.copy()
mask = rng.random(img.shape[:2])
sp_noisy[mask < 0.04] = 0
sp_noisy[mask > 0.96] = 255

results = {
    "gaussian noise": gauss_noisy,
    "  -> GaussianBlur": cv2.GaussianBlur(gauss_noisy, (5, 5), 0),
    "  -> NL-means": cv2.fastNlMeansDenoisingColored(gauss_noisy, None, 10, 10, 7, 21),
    "salt & pepper": sp_noisy,
    "  -> GaussianBlur ": cv2.GaussianBlur(sp_noisy, (5, 5), 0),
    "  -> medianBlur": cv2.medianBlur(sp_noisy, 3),
}
titles = []
for name, out in results.items():
    psnr = cv2.PSNR(img, out)
    print(f"{name:20s} PSNR = {psnr:5.2f} dB")
    titles.append(f"{name.strip()} {psnr:.1f}dB")
show("Denoising", grid([img, *results.values()], ["clean", *titles], cols=4, cell_width=240))
wait(0)
close()
