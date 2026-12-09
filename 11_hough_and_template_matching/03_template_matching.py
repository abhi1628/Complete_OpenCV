"""Template matching: slide a template over the image and score each position (single and multiple)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

img = load("messi5.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
template = gray[280:340, 330:390].copy()  # the ball
# search a darker, noisier copy so the score is not a trivial 1.0
noise = np.random.default_rng(0).normal(0, 12, gray.shape)
gray = np.clip(gray * 0.8 + noise, 0, 255).astype(np.uint8)
th, tw = template.shape

methods = ["TM_CCOEFF_NORMED", "TM_CCORR_NORMED", "TM_SQDIFF_NORMED"]
tiles, titles = [], []
for name in methods:
    m = getattr(cv2, name)
    res = cv2.matchTemplate(gray, template, m)
    min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(res)
    top_left = min_loc if m == cv2.TM_SQDIFF_NORMED else max_loc  # SQDIFF: best = minimum
    out = img.copy()
    cv2.rectangle(out, top_left, (top_left[0] + tw, top_left[1] + th), (0, 0, 255), 2)
    tiles += [res, out]
    titles += [f"{name} map", f"best at {top_left}"]
    print(f"{name:18s} best={top_left} score={(min_v if m == cv2.TM_SQDIFF_NORMED else max_v):.3f}")

# Multiple matches: threshold the score map, then suppress overlapping hits with NMS.
# Template = one red diamond pip, cut out automatically from the cards image.
board = load("cards.png")
bgray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
red = cv2.inRange(cv2.cvtColor(board, cv2.COLOR_BGR2HSV), (0, 80, 80), (10, 255, 255))
n, _, stats, _ = cv2.connectedComponentsWithStats(red)
big = stats[1:][stats[1:, cv2.CC_STAT_AREA] > 60]
x, y, w, h = big[np.argsort(big[:, cv2.CC_STAT_AREA])[len(big) // 2]][:4]  # a typical pip
templ = bgray[y - 2:y + h + 2, x - 2:x + w + 2]
res = cv2.matchTemplate(bgray, templ, cv2.TM_CCOEFF_NORMED)
ys, xs = np.where(res >= 0.75)
boxes = [[int(x), int(y), templ.shape[1], templ.shape[0]] for x, y in zip(xs, ys)]
keep = np.array(cv2.dnn.NMSBoxes(boxes, [float(res[y, x]) for x, y in zip(xs, ys)], 0.75, 0.3)).flatten()
multi = board.copy()
for i in keep:
    x, y, w, h = boxes[i]
    cv2.rectangle(multi, (x, y), (x + w, y + h), (255, 0, 0), 2)
print(f"multi-match: {len(keep)} pips found (score >= 0.75) out of {len(big)} red blobs")
print("(a small diamond still looks alike after a small rotation; large rotations or scale changes break matching)")
tiles.append(multi)
titles.append("multi-match + NMS")
show("Template matching", grid(tiles, titles, cols=2, cell_width=360))
wait(0)
close()
