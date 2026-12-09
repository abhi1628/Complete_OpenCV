"""Merge several exposures into one well-exposed image (Mertens exposure fusion, no camera response needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

# Simulate a bracketed burst from one photo: an under-, a normal and an over-exposed shot.
base = load("building.jpg").astype(np.float32) / 255.0
linear = base ** 2.2                                    # undo display gamma -> "scene light"
exposures = []
for ev in (-2.0, 0.0, 2.0):
    shot = np.clip(linear * (2 ** ev), 0, 1) ** (1 / 2.2)   # expose, clip highlights, re-apply gamma
    exposures.append((shot * 255).astype(np.uint8))

merge = cv2.createMergeMertens()  # weights pixels by contrast, saturation and well-exposedness
fused = merge.process(exposures)
fused8 = np.clip(fused * 255, 0, 255).astype(np.uint8)
for ev, e in zip((-2, 0, 2), exposures):
    clipped = np.mean((e == 0) | (e == 255))
    print(f"EV {ev:+d}: {clipped:.1%} clipped pixels")
print(f"fused: {np.mean((fused8 == 0) | (fused8 == 255)):.1%} clipped pixels")
show("Exposure fusion", grid([*exposures, fused8], ["EV -2", "EV 0", "EV +2", "Mertens fusion"], cols=4,
                             cell_width=280))
wait(0)
close()
