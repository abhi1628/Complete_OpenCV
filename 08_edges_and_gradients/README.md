# 08 Edges and gradients

## Theory

An edge is a place where intensity changes quickly, i.e. where the image **gradient**
`(dI/dx, dI/dy)` is large. Its magnitude `sqrt(gx^2 + gy^2)` says how strong the edge is and its
angle `atan2(gy, gx)` points across the edge.

### Derivative filters

- **Sobel** combines a derivative in one direction with smoothing in the other
  (`[[-1,0,1],[-2,0,2],[-1,0,1]]` for x). `ksize` 1, 3, 5 or 7.
- **Scharr** is a 3x3 kernel with better rotation accuracy than 3x3 Sobel.
- **Laplacian** is the second derivative `d2I/dx2 + d2I/dy2`; edges are its zero crossings. It is
  very sensitive to noise, so blur first (Laplacian of Gaussian).

Derivatives are negative on one side of an edge. Computing them into `CV_8U` clips the negatives and
loses half the edges; use `CV_16S` or `CV_32F` and take the absolute value for display.

### Canny edge detector

1. **Smooth** with a Gaussian to suppress noise.
2. **Gradient** magnitude and direction with Sobel.
3. **Non-maximum suppression**: keep a pixel only if its magnitude is the largest along the gradient
   direction, which thins edges to one pixel.
4. **Hysteresis**: pixels above `high` are edges; pixels between `low` and `high` are kept only if
   connected to a strong edge. Recommended `high:low` ratio is 2:1 to 3:1.

`03_canny_step_by_step.py` implements all four stages in NumPy and matches `cv2.Canny` exactly
(IoU 1.00). A common automatic choice is `low = 0.67 * median`, `high = 1.33 * median`.

## Scripts

| Script | What it shows | Original |
|---|---|---|
| `01_canny_edge.py` | the original `Canny(100, 100)` vs blur + `Canny(100, 200)` vs auto thresholds | `edge.py` |
| `02_sobel_scharr_laplacian.py` | x/y gradients, magnitude, direction as colour, the `CV_8U` mistake | new |
| `03_canny_step_by_step.py` | Canny re-implemented stage by stage | new |
