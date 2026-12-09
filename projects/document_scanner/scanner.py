"""Document scanner: find a page in a photo, flatten it to a top-down view and clean it up like a scan.

Pipeline
  1. downscale for speed, grayscale, blur
  2. page mask from brightness (Otsu) - or, if that fails, Canny edges + morphological close
  3. largest contour that approximates to 4 corners (fallback: minAreaRect of the largest region)
  4. order corners TL, TR, BR, BL and compute the output size from the edge lengths
  5. perspective warp on the full-resolution image
  6. "scan" look: remove uneven illumination (divide by blurred background) + adaptive threshold

Usage
  python scanner.py                       # uses data/document_photo.jpg
  python scanner.py photo.jpg [more.jpg]  # your own photos; results go to outputs/scanner/
  python scanner.py photo.jpg --paper a4  # force the A4 aspect ratio
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, data_path, grid, output_dir, show, wait

WORK_HEIGHT = 600  # detection runs on a resized copy


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as TL, TR, BR, BL (sum and difference of coordinates trick)."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _quad_from_mask(mask: np.ndarray, min_area: float):
    """Largest contour of a binary mask that simplifies to 4 corners, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area:
            break
        hull = cv2.convexHull(c)
        for eps in (0.02, 0.03, 0.05):  # loosen the approximation until we get 4 points
            approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                return approx
    return None


def find_page(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Locate the page corners in full-resolution coordinates. Returns (corners, debug images).

    Two cues are tried in turn:
      a) brightness - paper is usually the brightest, least saturated large region (Otsu threshold)
      b) edges - Canny + closing, for light backgrounds where (a) fails
    """
    ratio = image.shape[0] / WORK_HEIGHT
    small = cv2.resize(image, (round(image.shape[1] / ratio), WORK_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    min_area = 0.1 * small.shape[0] * small.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=2)   # fill text holes
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)                   # drop small bright bits

    v = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)

    quad, method, mask = None, "", bright
    for name, m in (("brightness", bright), ("edges", edges)):
        quad = _quad_from_mask(m, min_area)
        if quad is not None:
            method, mask = name, m
            break
    if quad is None:  # last resort: rotated bounding box of the largest bright region
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError("no page-like region found")
        quad = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
        method = "minAreaRect fallback"
    corners = order_corners(np.asarray(quad, np.float32)) * ratio

    outline = small.copy()
    cv2.drawContours(outline, [(corners / ratio).astype(np.int32)], -1, (0, 255, 0), 3)
    for p in (corners / ratio).astype(int):
        cv2.circle(outline, tuple(int(v) for v in p), 7, (0, 0, 255), -1)
    return corners, {"mask": mask, "outline": outline, "method": method}


PAPER_RATIOS = {"a4": 297 / 210, "letter": 11 / 8.5}


def warp_page(image: np.ndarray, corners: np.ndarray, paper: str | None = None) -> np.ndarray:
    """Warp to a rectangle. Edge lengths in the photo underestimate the side tilted away from the
    camera, so pass paper='a4' or 'letter' to force the true aspect ratio when you know it."""
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if paper:
        height = int(width * PAPER_RATIOS[paper])
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, M, (width, height), flags=cv2.INTER_CUBIC)


def scan_effect(page: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean gray 'photocopy', binary black/white scan)."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    # estimate the paper's illumination with a large median blur of a dilated copy, then divide it out
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    flat = cv2.divide(gray, background, scale=255)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)
    binary = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
    return flat, binary


def scan(path: Path, paper: str | None = None) -> dict:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    corners, debug = find_page(image)
    page = warp_page(image, corners, paper)
    flat, binary = scan_effect(page)
    out = output_dir("scanner")
    cv2.imwrite(str(out / f"{path.stem}_page.jpg"), page)
    cv2.imwrite(str(out / f"{path.stem}_scan.png"), binary)
    print(f"{path.name}: corners (TL, TR, BR, BL) = {corners.round().astype(int).tolist()} via {debug['method']}")
    print(f"  page size {page.shape[1]}x{page.shape[0]} -> {out.relative_to(out.parents[1])}/{path.stem}_scan.png")
    show(f"scan {path.stem}", grid([debug["mask"], debug["outline"], page, binary],
                                   [f"1. {debug['method']} mask", "2. page corners", "3. warped", "4. scan"],
                                   cols=4, cell_width=300))
    return {"corners": corners, "page": page, "scan": binary}


def main(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="*", type=Path, help="photos to scan (default: data/document_photo.jpg)")
    parser.add_argument("--paper", choices=sorted(PAPER_RATIOS), help="force the page aspect ratio")
    args = parser.parse_args(argv)
    paths = args.images or [data_path("document_photo.jpg")]
    paper = args.paper or (None if args.images else "letter")  # the bundled sample is US letter
    for p in paths:
        scan(p, paper)
    wait(0)
    close()


if __name__ == "__main__":
    main(sys.argv[1:])
