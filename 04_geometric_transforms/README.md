# 04 Geometric transforms: resize, rotate, warp, pyramids

## Theory

A geometric transform moves pixels: for every output pixel OpenCV computes where it came from in the
input (inverse mapping) and **interpolates** a value there.

### Resizing and interpolation

`cv2.resize(img, (width, height))` or `cv2.resize(img, None, fx=, fy=)`.

| Flag | How the value is computed | Use for |
|---|---|---|
| `INTER_NEAREST` | nearest pixel | label maps, masks (never invents new values); blocky |
| `INTER_LINEAR` | bilinear, 2x2 neighbours (default) | fast general purpose |
| `INTER_AREA` | average of the covered input area | **shrinking** - avoids aliasing/moire |
| `INTER_CUBIC` | bicubic, 4x4 neighbours | **enlarging** - smoother than linear |
| `INTER_LANCZOS4` | windowed sinc, 8x8 neighbours | best enlargement quality, slowest |

Shrinking with nearest or linear skips pixels, so fine patterns alias. Enlarging with `INTER_AREA`
behaves like nearest neighbour, which is why the original `upsampling.py` looked blocky.

### Affine transforms (2x3 matrix)

`[x', y']^T = A [x, y]^T + b` preserves straight lines and parallelism. Translation, rotation,
scaling and shear are special cases. Build them with:

- translation: `[[1, 0, tx], [0, 1, ty]]`
- rotation about a point: `cv2.getRotationMatrix2D(center, angle_deg, scale)` (positive = counter-clockwise)
- from 3 point pairs: `cv2.getAffineTransform(src3, dst3)`

Apply with `cv2.warpAffine(img, M, (w, h))`; undo with `cv2.invertAffineTransform(M)`. A rotated
image no longer fits its old canvas; enlarge the output size and shift the matrix (see `rotate_bound`).
For exact 90-degree steps use `cv2.rotate` (no interpolation) and for mirroring `cv2.flip`.

### Perspective transforms / homographies (3x3 matrix)

A homography maps one plane to another in homogeneous coordinates:
`[x', y', w']^T = H [x, y, 1]^T`, then divide by `w'`. Lines stay straight but parallel lines may meet,
which models a camera looking at a flat object from an angle. Four point pairs define `H`
(`cv2.getPerspectiveTransform`); with many noisy pairs use `cv2.findHomography(..., cv2.RANSAC)` (topic 12).
Apply with `cv2.warpPerspective`; map individual points with `cv2.perspectiveTransform`.

### Image pyramids

A **Gaussian pyramid** repeatedly blurs and halves the image (`pyrDown`). A **Laplacian pyramid**
stores the detail lost at each step: `L_i = G_i - pyrUp(G_{i+1})`. Collapsing it (upsample and add)
gives the image back. Blending two Laplacian pyramids level by level joins two images with a seam that
is wide for coarse structure and narrow for fine detail, which hides it.

## Scripts

| Script | What it shows | Original |
|---|---|---|
| `01_change_width.py` | fixed width, stretched vs aspect kept | `change_width.py` |
| `02_change_height.py` | fixed height + reusable `resize_keep_aspect` | `change_height.py` |
| `03_downsampling.py` | 20 % size, `INTER_AREA` vs `INTER_NEAREST` aliasing | `downsampling.py` |
| `04_upsampling.py` | 200 % size with `INTER_CUBIC`, why not `INTER_AREA` | `upsampling.py` |
| `05_rescaling.py` | `fx/fy` vs absolute size vs interpolation | `rescaling.py` |
| `06_interpolation_comparison.py` | all interpolation flags, quality and speed | new |
| `07_translate_rotate_flip.py` | translation, rotation (cropped and full), `rotate`, `flip` | new |
| `08_affine_transform.py` | 3-point affine, shear, inverse | new |
| `09_perspective_transform.py` | 4-point homography: top-down sudoku | new |
| `10_image_pyramids.py` | Gaussian/Laplacian pyramids, apple-orange blend | new |
