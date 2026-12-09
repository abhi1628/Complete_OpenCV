# 11 Hough transforms and template matching

## Theory

### Hough line transform

A line can be written as `rho = x cos(theta) + y sin(theta)`. Each edge pixel votes for every
`(rho, theta)` line passing through it; real lines collect many votes and appear as peaks in the
accumulator.

- `cv2.HoughLines(edges, rho_res, theta_res, threshold)` returns infinite lines `(rho, theta)`.
- `cv2.HoughLinesP(..., minLineLength, maxLineGap)` (probabilistic) samples edge points and returns
  finite segments `(x1, y1, x2, y2)`; usually what you want.

### Hough circle transform

`cv2.HoughCircles(gray, HOUGH_GRADIENT, dp, minDist, param1, param2, minRadius, maxRadius)` uses the
gradient direction to vote for centres along each edge normal, then picks radii. `param1` is the
Canny high threshold, `param2` the accumulator threshold (lower = more, possibly false, circles).
Blur the image first (median blur works well).

### Template matching

`cv2.matchTemplate(image, template, method)` slides the template over the image and scores every
position, returning a map of size `(H - h + 1, W - w + 1)`; `cv2.minMaxLoc` finds the best one.

| Method | Best match | Notes |
|---|---|---|
| `TM_SQDIFF_NORMED` | minimum | sum of squared differences |
| `TM_CCORR_NORMED` | maximum | correlation; biased toward bright areas |
| `TM_CCOEFF_NORMED` | maximum | correlation after mean removal; robust to brightness offset |

For several occurrences threshold the score map and remove overlapping hits with non-maximum
suppression (`cv2.dnn.NMSBoxes`). Template matching is not scale or rotation invariant; for that use
features (topic 12).

## Scripts

| Script | What it shows |
|---|---|
| `01_hough_lines.py` | standard vs probabilistic Hough on a sudoku grid |
| `02_hough_circles.py` | detecting and counting round sweets |
| `03_template_matching.py` | three methods on a noisy image; multiple matches + NMS on playing cards |

## Pitfalls

OpenCV 4 returns Hough results shaped `(N, 1, k)`, OpenCV 5 may return `(N, k)`. The scripts call
`.reshape(-1, k)` so they work on both.
