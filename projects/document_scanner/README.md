# Document scanner

Turns a phone photo of a page into a flat, high-contrast scan.

![result](../../docs/images/document_scanner.jpg)

```bash
python scanner.py                       # bundled sample: data/document_photo.jpg
python scanner.py photo.jpg --paper a4  # your own photo, forcing A4 proportions
```

Results go to `outputs/scanner/` (`*_page.jpg` colour warp, `*_scan.png` black and white).

## How it works

1. **Downscale** to 600 px height for detection; the final warp uses the full-resolution image.
2. **Page mask.** Paper is usually the brightest large region, so Otsu thresholding plus closing
   (fills the text) and opening (removes small bright bits) gives a solid page blob. If that fails,
   e.g. a white page on a white desk, Canny edges plus closing are tried instead.
3. **Corners.** The largest contour's convex hull is simplified with `approxPolyDP` at increasing
   tolerance until it has 4 vertices; if none does, the rotated bounding box is used.
4. **Ordering.** Top-left has the smallest `x + y`, bottom-right the largest, top-right the smallest
   `y - x`, bottom-left the largest.
5. **Perspective warp.** Output width/height come from the longer of each pair of opposite edges, or
   from `--paper` (A4 1.414, letter 1.294), since edges tilted away from the camera look shorter.
6. **Scan look.** The paper's illumination is estimated with a dilated, heavily median-blurred copy
   and divided out, which removes shadows and gradients; an adaptive threshold then gives clean black text.

## Accuracy

`data/document_photo.jpg` was rendered by `make_sample.py` with known page corners. The scanner
recovers them within 4 px on a 1200x900 image; `tests/test_scripts.py` checks this.

## Limitations and next steps

- Needs all four page corners visible and the page to stand out from the background.
- Curled pages are not flattened (that needs a mesh/dewarping model).
- Natural extensions: OCR with Tesseract on the scan, multi-page PDF export, a live webcam mode that
  captures when the detected quad is stable for a second.
