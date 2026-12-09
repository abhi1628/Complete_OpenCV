"""Resize an image and save it to disk with cv2.imwrite.

Original: saveimage.py
Fixes: the comment said "read image as grey scale" but the flag was IMREAD_UNCHANGED;
input/output paths were hard-coded Windows paths (output folder may not exist, which makes
imwrite return False silently); added JPEG/PNG quality parameters.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, load, output_dir, show, wait

# read image unchanged (keeps an alpha channel if the file has one)
img = load("originals/groot.jpg", cv2.IMREAD_UNCHANGED)

scale_percent = 20  # percent of original size
width = int(img.shape[1] * scale_percent / 100)
height = int(img.shape[0] * scale_percent / 100)
dim = (width, height)  # cv2.resize takes (width, height), not (rows, cols)

# resize image (INTER_AREA is the best choice for shrinking)
resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
print("Resized Dimensions : ", resized.shape)

show("Resized image", resized)
wait(0)
close()

# save image - the extension picks the encoder
out = output_dir()
status = cv2.imwrite(str(out / "groot_resized.jpg"), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("Image written to file-system : ", status)

# PNG is lossless; compression 0 (fast, big) .. 9 (slow, small)
status_png = cv2.imwrite(str(out / "groot_resized.png"), resized, [cv2.IMWRITE_PNG_COMPRESSION, 6])
print("PNG written : ", status_png)
for f in sorted(out.iterdir()):
    print(f"  {f.name:22s} {f.stat().st_size / 1024:7.1f} KB")
