# 12 Feature detection, description and matching

## Theory

Local features are distinctive points (corners, blobs) plus a **descriptor** - a vector summarising
the patch around each point - that can be found again in another image of the same scene.

### Detectors

- **Harris**: in a window, the structure tensor `M = sum [[Ix^2, IxIy], [IxIy, Iy^2]]` has two large
  eigenvalues at a corner. Response `R = det(M) - k trace(M)^2`.
- **Shi-Tomasi** (`goodFeaturesToTrack`): score `min(lambda1, lambda2)`; returns the N best, spaced corners.
  `cornerSubPix` refines them to sub-pixel accuracy.
- **FAST**: a pixel is a corner if a contiguous arc of 9+ pixels on a 16-pixel circle is all brighter
  or all darker. Very fast; no descriptor.
- **Blob detectors**: SIFT uses extrema of the Difference of Gaussians across scales; `SimpleBlobDetector`
  thresholds at several levels and filters by area, circularity, convexity and inertia.

### Descriptors

| Method | Descriptor | Distance | Invariance | Notes |
|---|---|---|---|---|
| ORB | 256-bit binary (rotated BRIEF) | Hamming | rotation, some scale | fast, free |
| SIFT | 128 floats (gradient histograms) | L2 | scale, rotation, some viewpoint | patent expired 2020, in main OpenCV |
| AKAZE | binary (M-LDB) | Hamming | scale, rotation | nonlinear scale space; in `xfeatures2d` on OpenCV 5 |

### Matching

- **Brute force** (`BFMatcher`) compares every pair. Use `NORM_HAMMING` for binary descriptors and
  `NORM_L2` for SIFT. `crossCheck=True` keeps only mutual best matches.
- **FLANN** builds approximate nearest-neighbour indexes (kd-trees for floats, LSH for binary); faster
  for large sets.
- **Lowe's ratio test**: with `knnMatch(k=2)`, keep a match only if
  `best.distance < 0.75 * second_best.distance`. It removes ambiguous matches (repetitive texture).

### Homography with RANSAC

Matches still contain outliers. **RANSAC** repeatedly fits a homography to 4 random matches and counts
how many other matches agree within a reprojection threshold; the model with most inliers wins and is
refined on all of them. `cv2.findHomography(src, dst, cv2.RANSAC, 5.0)` returns `H` and the inlier mask.
This is the core of object recognition, panorama stitching (see `projects/panorama_stitcher`) and AR.

## Scripts

| Script | What it shows |
|---|---|
| `01_harris_and_shi_tomasi.py` | Harris response, Shi-Tomasi corners, sub-pixel refinement |
| `02_keypoint_detectors.py` | FAST vs ORB vs SIFT vs AKAZE: counts, time, descriptor size |
| `03_feature_matching.py` | ORB + brute force; SIFT + FLANN + ratio test |
| `04_homography_object_detection.py` | locate a box in a cluttered scene, RANSAC inliers |
| `05_blob_detector.py` | `SimpleBlobDetector` parameter filtering |
