"""Panorama stitcher built from first principles, compared with OpenCV's high-level cv2.Stitcher.

Our pipeline (pairwise, left-to-right, middle image as the reference)
  1. SIFT keypoints + descriptors for every image
  2. kNN matching + Lowe ratio test
  3. RANSAC homography between neighbours; chain them so every image maps into the middle one
  4. compute the output canvas from all warped corners, warp every image
  5. feather blending: weight each pixel by its distance to the image border, so seams fade out

Usage
  python panorama.py                          # data/stitching/boat1..3.jpg (river panorama)
  python panorama.py a.jpg b.jpg c.jpg        # your own overlapping photos, left to right
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, data_path, grid, output_dir, show, wait

RATIO = 0.75
MIN_INLIERS = 30


def features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create(nfeatures=4000).detectAndCompute(gray, None)


def pair_homography(f_src, f_dst):
    """Homography mapping points of the src image into the dst image."""
    (k1, d1), (k2, d2) = f_src, f_dst
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < RATIO * n.distance]
    if len(good) < MIN_INLIERS:
        raise RuntimeError(f"only {len(good)} good matches - do the images overlap?")
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    inliers = int(mask.sum())
    if inliers < MIN_INLIERS:
        raise RuntimeError(f"only {inliers} RANSAC inliers")
    return H, len(good), inliers


def feather_weight(h, w):
    """1 in the centre, falling to 0 at the borders (distance transform of the image rectangle)."""
    mask = np.zeros((h, w), np.uint8)
    mask[1:-1, 1:-1] = 255
    d = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    return d / d.max()


def stitch(images: list[np.ndarray]) -> tuple[np.ndarray, list[str]]:
    log = []
    feats = [features(im) for im in images]
    ref = len(images) // 2
    Hs = [np.eye(3) for _ in images]
    # images left of the reference: chain i -> i+1 -> ... -> ref
    for i in range(ref - 1, -1, -1):
        H, good, inl = pair_homography(feats[i], feats[i + 1])
        Hs[i] = Hs[i + 1] @ H
        log.append(f"image {i} -> {i + 1}: {good} matches, {inl} inliers")
    for i in range(ref + 1, len(images)):
        H, good, inl = pair_homography(feats[i], feats[i - 1])
        Hs[i] = Hs[i - 1] @ H
        log.append(f"image {i} -> {i - 1}: {good} matches, {inl} inliers")

    # canvas bounds from all warped corners
    corners = []
    for im, H in zip(images, Hs):
        h, w = im.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, H))
    pts = np.concatenate(corners).reshape(-1, 2)
    x_min, y_min = np.floor(pts.min(0)).astype(int)
    x_max, y_max = np.ceil(pts.max(0)).astype(int)
    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], np.float64)  # shift into positive coords
    size = (int(x_max - x_min), int(y_max - y_min))
    log.append(f"canvas {size[0]}x{size[1]}")

    acc = np.zeros((size[1], size[0], 3), np.float64)
    wsum = np.zeros((size[1], size[0]), np.float64)
    for im, H in zip(images, Hs):
        M = T @ H
        warped = cv2.warpPerspective(im, M, size).astype(np.float64)
        weight = cv2.warpPerspective(feather_weight(*im.shape[:2]).astype(np.float32), M, size).astype(np.float64)
        acc += warped * weight[..., None]
        wsum += weight
    pano = (acc / np.maximum(wsum, 1e-6)[..., None]).astype(np.uint8)
    pano[wsum == 0] = 0
    return crop_black(pano), log


def crop_black(img):
    """Crop to the bounding box of non-black pixels."""
    ys, xs = np.where(img.max(axis=2) > 0)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else img


def main(argv):
    paths = [Path(a) for a in argv] or sorted(data_path("stitching").glob("boat*.jpg"))
    images = [cv2.imread(str(p)) for p in paths]
    if any(im is None for im in images) or len(images) < 2:
        raise SystemExit("need at least two readable images")
    out = output_dir("panorama")

    t = time.perf_counter()
    ours, log = stitch(images)
    t_ours = time.perf_counter() - t
    for line in log:
        print(line)
    print(f"our pipeline: {ours.shape[1]}x{ours.shape[0]} in {t_ours:.2f} s")
    cv2.imwrite(str(out / "panorama_ours.jpg"), ours)

    t = time.perf_counter()
    status, theirs = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(images)
    t_cv = time.perf_counter() - t
    tiles, titles = [ours], ["our homography + feather blend"]
    if status == cv2.Stitcher_OK:
        cv2.imwrite(str(out / "panorama_cv2_stitcher.jpg"), theirs)
        print(f"cv2.Stitcher: {theirs.shape[1]}x{theirs.shape[0]} in {t_cv:.2f} s "
              "(adds bundle adjustment, spherical warping, exposure compensation, multi-band blending)")
        tiles.append(theirs)
        titles.append("cv2.Stitcher (reference)")
    else:
        print(f"cv2.Stitcher failed with status {status}")
    show("inputs", grid(images, [p.name for p in paths], cols=len(images), cell_width=300))
    show("panoramas", grid(tiles, titles, cols=1, cell_width=1000))
    wait(0)
    close()


if __name__ == "__main__":
    main(sys.argv[1:])
