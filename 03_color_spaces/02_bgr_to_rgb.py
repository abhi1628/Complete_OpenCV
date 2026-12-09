"""Convert BGR (OpenCV's order) to RGB (what Matplotlib, PIL and most DL frameworks expect).

Original: color_2_rgb.py
Fixes: Windows path; added destroyAllWindows. Showing an RGB array with cv.imshow swaps red and
blue because imshow assumes BGR - the script now also shows it correctly with Matplotlib.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cv_helpers import close, grid, load, output_dir, show, wait

org_img = load("originals/groot_resized.jpg")
rgb_img = cv.cvtColor(org_img, cv.COLOR_BGR2RGB)  # same as org_img[:, :, ::-1]

show("RGB vs BGR in imshow", grid([org_img, rgb_img], ["BGR in imshow (correct)", "RGB in imshow (swapped)"], cols=2))

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(org_img)
axes[0].set_title("BGR in matplotlib (wrong)")
axes[1].imshow(rgb_img)
axes[1].set_title("RGB in matplotlib (correct)")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
out = output_dir() / "matplotlib_rgb.png"
fig.savefig(out, dpi=90)
print("saved", out.name)
wait(0)
close()
