"""Deep learning with cv2.dnn: classify images with EfficientNet-Lite0 (ImageNet, 1000 classes).

The model (18 MB) is downloaded into models/ on first run. cv2.dnn runs it on the CPU with no
PyTorch/TensorFlow installed. The pre-processing lives in cv_models.py:
centre crop -> 224x224 -> RGB -> scale to [-1, 1] -> NCHW blob.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from cv_helpers import close, grid, label, load, show, wait
from cv_models import EfficientNetLite0

model = EfficientNetLite0()
tiles, titles = [], []
for name in ("squirrel_cls.jpg", "butterfly.jpg", "orange.jpg", "apple.jpg", "originals/mjolnir.jpg", "baboon.jpg"):
    img = load(name)
    preds = model.classify(img, top_k=3)
    print(f"{name:24s} " + " | ".join(f"{lbl} {p:.2f}" for lbl, p in preds))
    tile = cv2.resize(img, (300, int(300 * img.shape[0] / img.shape[1])))
    for k, (lbl, p) in enumerate(preds):
        label(tile, f"{lbl} {p:.0%}", (6, tile.shape[0] - 26 * (3 - k)), scale=0.5)
    tiles.append(tile)
    titles.append(name.split("/")[-1])
show("DNN classification", grid(tiles, None, cols=3, cell_width=300))
wait(0)
close()
