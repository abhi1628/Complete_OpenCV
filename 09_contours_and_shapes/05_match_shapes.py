"""Compare shapes with Hu moments (cv2.matchShapes) - invariant to translation, scale and rotation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, show, wait


def shape_mask(kind, size=200, angle=0, scale=1.0):
    m = np.zeros((size, size), np.uint8)
    c = size // 2
    r = int(60 * scale)
    if kind == "star":
        pts = [(c + (r if i % 2 == 0 else r // 2) * np.cos(np.pi * i / 5 + np.radians(angle)),
                c + (r if i % 2 == 0 else r // 2) * np.sin(np.pi * i / 5 + np.radians(angle))) for i in range(10)]
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    elif kind == "rect":
        box = cv2.boxPoints(((c, c), (2 * r, r), angle)).astype(np.int32)
        cv2.fillPoly(m, [box], 255)
    else:
        cv2.circle(m, (c, c), r, 255, -1)
    return m


def contour(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cs, key=cv2.contourArea)


reference = contour(shape_mask("star"))
candidates = {
    "star rotated 40": shape_mask("star", angle=40),
    "star scaled 0.6": shape_mask("star", scale=0.6),
    "rectangle": shape_mask("rect", angle=20),
    "circle": shape_mask("circle"),
}
row = [cv2.cvtColor(shape_mask("star"), cv2.COLOR_GRAY2BGR)]
cv2.putText(row[0], "reference", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
for name, m in candidates.items():
    d = cv2.matchShapes(reference, contour(m), cv2.CONTOURS_MATCH_I1, 0)  # 0 = identical
    print(f"{name:16s} distance = {d:.4f}")
    tile = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    cv2.putText(tile, f"{name}: {d:.3f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    row.append(tile)
hu = cv2.HuMoments(cv2.moments(reference)).ravel()
print("Hu moments (log scale):", (-np.sign(hu) * np.log10(np.abs(hu))).round(2))
show("Shape matching", cv2.hconcat(row))
wait(0)
close()
