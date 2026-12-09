# Panorama stitcher

Stitches overlapping photos into a panorama with a pipeline written step by step, and compares it
with OpenCV's `cv2.Stitcher`.

![panorama](../../docs/images/panorama.jpg)

```bash
python panorama.py                          # data/stitching/boat1..3.jpg
python panorama.py left.jpg middle.jpg right.jpg
```

Outputs in `outputs/panorama/`: `panorama_ours.jpg`, `panorama_cv2_stitcher.jpg`.

## Pipeline

1. **Features**: SIFT keypoints and descriptors in every image (up to 4,000 each).
2. **Matching**: 2-nearest-neighbour matching with Lowe's ratio test (0.75).
3. **Geometry**: RANSAC homography between neighbouring images (4 px threshold). On the sample:
   453 matches / 418 inliers and 372 / 302.
4. **Reference frame**: the middle image stays fixed; homographies are chained so every image maps
   into it. This keeps distortion symmetric instead of growing toward one end.
5. **Canvas**: all warped corners give the output bounds; a translation keeps coordinates positive.
6. **Feather blending**: each image's weight is its distance to its own border (distance transform),
   so overlapping images fade into each other instead of showing a hard seam.

## Compared with `cv2.Stitcher`

`cv2.Stitcher` additionally runs **bundle adjustment** (refines all camera parameters jointly),
**wave correction**, **spherical/cylindrical warping** (so wide panoramas do not stretch at the edges),
**exposure compensation** and **multi-band blending** along optimal seams. With three images the
plain homography result is close; with more images or a wide field of view, planar warping stretches
the outer images heavily, which is why real stitchers project onto a cylinder or sphere.

## Next steps

Cylindrical warping before matching, gain compensation per image, Laplacian pyramid (multi-band)
blending - the building blocks are in topics 04 and 12.
