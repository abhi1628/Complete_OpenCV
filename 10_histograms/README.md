# 10 Histograms

## Theory

A histogram counts how many pixels fall in each intensity bin. It summarises brightness (where the
mass is) and contrast (how spread out it is) and ignores where pixels are.
`cv2.calcHist([img], [channel], mask, [bins], [range])` - all arguments are lists because it can build
multi-dimensional histograms (for example Hue x Saturation).

### Histogram equalisation

Maps intensities through the normalised cumulative histogram (CDF):
`out = round(255 * CDF(in))`. The output histogram is roughly flat, so contrast is stretched where
most pixels are. It is global: one bright window can dominate the result.

**CLAHE** (Contrast Limited Adaptive Histogram Equalisation) equalises each tile of a grid
separately, clips each tile's histogram at `clipLimit` to avoid amplifying noise, and interpolates
between tiles to hide the seams. For colour images apply it to the L channel of Lab (or V of HSV);
equalising B, G and R separately changes the colours.

### Comparing histograms

`cv2.compareHist(h1, h2, method)`:

| Method | Identical images give | Better match |
|---|---|---|
| `HISTCMP_CORREL` | 1 | higher |
| `HISTCMP_CHISQR` | 0 | lower |
| `HISTCMP_INTERSECT` | sum of the histogram | higher |
| `HISTCMP_BHATTACHARYYA` | 0 | lower |

Normalise histograms first so images of different sizes are comparable. Hue-Saturation histograms
ignore brightness, which makes them robust to lighting.

### Back projection

`calcBackProject` replaces each pixel by the value of its bin in a model histogram, producing a map
of "how much this pixel looks like the model". It is the input to MeanShift/CamShift tracking (topic 14).

## Scripts

| Script | What it shows |
|---|---|
| `01_calc_and_plot.py` | gray, masked and per-channel histograms plotted with Matplotlib |
| `02_equalization_and_clahe.py` | `equalizeHist` vs CLAHE; colour done right and wrong |
| `03_histogram_comparison.py` | image similarity ranking with four metrics |
| `04_backprojection.py` | segment grass from a sample patch |
