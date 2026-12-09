"""Compute grayscale and per-channel histograms with cv2.calcHist and plot them (also with a mask)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cv_helpers import load, output_dir

img = load("originals/scrappers.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# calcHist(images, channels, mask, histSize, ranges)
hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
mask = np.zeros(gray.shape, np.uint8)
h, w = gray.shape
mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 255
hist_mask = cv2.calcHist([gray], [0], mask, [256], [0, 256])
print("total pixels:", int(hist_gray.sum()), "| in mask:", int(hist_mask.sum()))
print("mean via histogram:", round(float((hist_gray.ravel() * np.arange(256)).sum() / hist_gray.sum()), 2),
      "| np.mean:", round(float(gray.mean()), 2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("image")
axes[0].axis("off")
axes[1].plot(hist_gray, color="black", label="whole image")
axes[1].plot(hist_mask, color="tab:orange", label="centre mask")
axes[1].set_title("grayscale histogram")
axes[1].legend()
for i, col in enumerate(("b", "g", "r")):
    axes[2].plot(cv2.calcHist([img], [i], None, [256], [0, 256]), color=col)
axes[2].set_title("B, G, R histograms")
for ax in axes[1:]:
    ax.set_xlim(0, 255)
fig.tight_layout()
out = output_dir() / "histograms.png"
fig.savefig(out, dpi=90)
print("saved", out.name)
