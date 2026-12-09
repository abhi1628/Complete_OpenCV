# 02 Image basics: pixels, channels, drawing, arithmetic, masks

## Theory

**Pixel access and ROIs.** `img[y, x]` returns the B, G, R values; `img[y1:y2, x1:x2]` is a
*region of interest* (ROI). Because ROIs are NumPy views, writing into one writes into the image,
which is how you paste one patch onto another. Per-pixel Python loops are 100-1000x slower than
vectorised NumPy or OpenCV calls; avoid them.

**Channels.** `cv2.split` separates a colour image into three single-channel (gray-looking) images,
`cv2.merge` stacks them back. Each channel alone shows *how much* of that colour is present.
Indexing (`img[:, :, 0]`) is faster than `split` when you need only one channel.

**Saturating arithmetic.** Images are `uint8`. NumPy wraps around on overflow (`250 + 10 = 4`),
while `cv2.add`/`cv2.subtract` saturate (`250 + 10 = 255`), which is what you want for brightness.
For contrast and brightness together use `cv2.convertScaleAbs(img, alpha, beta)` =
`saturate(|alpha * img + beta|)`.

**Gamma correction** applies `out = 255 * (in / 255) ** gamma`. Gamma < 1 brightens the shadows,
> 1 darkens them. Because there are only 256 possible inputs, a lookup table with `cv2.LUT` is the
fast way to apply any per-pixel intensity mapping.

**Blending.** `cv2.addWeighted(a, alpha, b, beta, gamma)` computes `alpha*a + beta*b + gamma`; with
`alpha + beta = 1` it is a cross-fade.

**Masks and bitwise operations.** A mask is a single-channel `uint8` image where 255 means
"selected". `bitwise_and(img, img, mask=m)` keeps only the selected pixels. AND / OR / XOR / NOT
combine masks the way set operations combine regions; they are also how logos with transparent
backgrounds are overlaid.

**Borders.** Filters need pixels beyond the image edge. `copyMakeBorder` shows the strategies
(constant, replicate, reflect, reflect-101, wrap); the same `BORDER_*` flags are accepted by every
filtering function. `BORDER_REFLECT_101` is OpenCV's default.

## Scripts

| Script | What it shows |
|---|---|
| `01_pixels_and_roi.py` | read/write pixels, copy a region to another place |
| `02_split_merge_channels.py` | split and merge B, G, R; channel-only colour views (original: `color_2_channels.py`) |
| `03_drawing_and_text.py` | lines, arrows, rectangles, circles, ellipses, polygons, markers, fonts |
| `04_arithmetic_and_blending.py` | saturation vs wrap-around, brightness/contrast, gamma LUT, `addWeighted` |
| `05_bitwise_and_masks.py` | AND/OR/XOR/NOT, logo overlay using the alpha channel as a mask |
| `06_borders_and_padding.py` | all border modes side by side |

## Pitfalls

- Drawing functions modify the image in place and need integer pixel coordinates.
- Colours are `(B, G, R)` tuples: `(0, 0, 255)` is red.
- On OpenCV 5 a 1-D array of up to four numbers passed to `cv2.add` is treated as a scalar; use 2-D
  arrays for single pixels.
