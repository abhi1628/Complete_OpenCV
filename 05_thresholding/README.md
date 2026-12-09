# 05 Thresholding

## Theory

Thresholding turns a gray image into a binary one: `dst = maxval if src > T else 0`. It is the first
step of most shape analysis (contours, connected components, OCR).

### Threshold types (`cv2.threshold(src, T, maxval, type)`)

| Type | Output when `src > T` | otherwise |
|---|---|---|
| `THRESH_BINARY` | maxval | 0 |
| `THRESH_BINARY_INV` | 0 | maxval |
| `THRESH_TRUNC` | T | src |
| `THRESH_TOZERO` | src | 0 |
| `THRESH_TOZERO_INV` | 0 | src |

### Choosing T automatically

- **Otsu** (`+ THRESH_OTSU`) tries every T and keeps the one that maximises the between-class variance
  `w0(T) w1(T) (mu0(T) - mu1(T))^2`, equivalently minimising the variance inside each class. It works
  when the histogram has two peaks (object and background). Blurring first makes the peaks cleaner.
  `02_otsu_and_triangle.py` re-implements it in 10 lines of NumPy and gets the same T.
- **Triangle** (`+ THRESH_TRIANGLE`) draws a line from the histogram peak to its far end and picks the
  bin farthest from that line. It suits images with one dominant peak (small objects on a large background).

The function returns `(T, binary)`; with Otsu/Triangle the passed T is ignored and the chosen one is returned.

### Adaptive thresholding

With uneven lighting no single T works. `cv2.adaptiveThreshold` computes a threshold per pixel from
its `blockSize x blockSize` neighbourhood: the mean (`ADAPTIVE_THRESH_MEAN_C`) or Gaussian-weighted
mean (`ADAPTIVE_THRESH_GAUSSIAN_C`) minus a constant `C`. Larger blocks follow lighting changes more
slowly; larger `C` removes more faint noise. `blockSize` must be odd.

## Scripts

| Script | What it shows |
|---|---|
| `01_simple_threshold.py` | the five types on a gradient |
| `02_otsu_and_triangle.py` | fixed vs Otsu vs blur + Otsu vs Triangle; Otsu in NumPy |
| `03_adaptive_threshold.py` | global vs adaptive on a sudoku photo with shading |

## Pitfalls

- Thresholding expects a single-channel image. Convert colour images first.
- For objects darker than the background use `THRESH_BINARY_INV`, because contour functions look for white objects.
