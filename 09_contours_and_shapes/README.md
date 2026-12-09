# 09 Contours and shape analysis

## Theory

A **contour** is the boundary of a connected white region in a binary image, stored as a list of
points. `cv2.findContours(binary, mode, method)` returns `(contours, hierarchy)`.

**Retrieval mode** decides which boundaries are returned:

| Mode | Returns |
|---|---|
| `RETR_EXTERNAL` | outer boundaries only (most common) |
| `RETR_LIST` | all boundaries, no relationships |
| `RETR_CCOMP` | two levels: outer boundaries and holes |
| `RETR_TREE` | full nesting; `hierarchy[i] = [next, previous, first_child, parent]` |

**Approximation method**: `CHAIN_APPROX_NONE` keeps every boundary pixel; `CHAIN_APPROX_SIMPLE`
compresses straight runs to their end points (a rectangle becomes 4 points).

### Features of a contour

| Feature | Function | Notes |
|---|---|---|
| area | `contourArea` | |
| perimeter | `arcLength(c, True)` | |
| centroid | `moments(c)` -> `(m10/m00, m01/m00)` | image moments `m_pq = sum x^p y^q` |
| upright box | `boundingRect` | aspect ratio = w/h, extent = area / box area |
| rotated box | `minAreaRect` + `boxPoints` | gives orientation |
| circle, ellipse | `minEnclosingCircle`, `fitEllipse` (needs >= 5 points) | |
| convex hull | `convexHull` | solidity = area / hull area; `convexityDefects` finds dents |
| simplified polygon | `approxPolyDP(c, epsilon, True)` | Douglas-Peucker; epsilon ~ 1-5 % of the perimeter |
| circularity | `4 pi area / perimeter^2` | 1.0 for a circle |

**Shape matching** with `matchShapes` compares the seven **Hu moments**, combinations of normalised
central moments that do not change under translation, scale and rotation (the 7th flips sign under
reflection).

**Connected components** (`connectedComponentsWithStats`) label every white region and return its
bounding box, area and centroid in one fast pass. Use them when you need counts and sizes but not the
boundary shape.

## Scripts

| Script | What it shows |
|---|---|
| `01_find_and_draw_contours.py` | modes, hierarchy colouring, SIMPLE vs NONE point counts |
| `02_contour_features.py` | table of area, perimeter, centroid, aspect, extent, solidity, circularity |
| `03_shape_detection.py` | triangle / square / rectangle / pentagon / hexagon / circle from vertex counts |
| `04_connected_components.py` | labels and per-blob statistics |
| `05_match_shapes.py` | Hu-moment distances are invariant to rotation and scale |
