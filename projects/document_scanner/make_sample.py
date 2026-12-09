"""Create data/document_photo.jpg: a printed page photographed at an angle on a desk, with uneven light.

The bundled photo was made with this script, so the scanner has a test input whose true
page corners are known (printed at the end) and can be checked against what the scanner finds.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import DATA, load


def make_page(w=850, h=1100):
    page = np.full((h, w, 3), 250, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "Quarterly Report", (60, 110), cv2.FONT_HERSHEY_DUPLEX, 1.6, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.line(page, (60, 135), (w - 60, 135), (40, 40, 40), 2)
    words = ("vision pipeline camera image feature model result metric frame detect track scene depth "
             "colour edge contour filter kernel matrix").split()
    rng = np.random.default_rng(3)
    y = 190
    for _ in range(14):
        line = " ".join(rng.choice(words, size=7))
        cv2.putText(page, line.capitalize() + ".", (60, y), font, 0.8, (30, 30, 30), 1, cv2.LINE_AA)
        y += 38
    # a small table
    x0, y0 = 60, y + 20
    for r in range(5):
        for c in range(4):
            cv2.rectangle(page, (x0 + c * 180, y0 + r * 50), (x0 + (c + 1) * 180, y0 + (r + 1) * 50), (60, 60, 60), 1)
            txt = ["Item", "Q1", "Q2", "Q3"][c] if r == 0 else (f"Row {r}" if c == 0 else f"{rng.integers(10, 99)}")
            cv2.putText(page, txt, (x0 + c * 180 + 12, y0 + r * 50 + 33), font, 0.7, (20, 20, 20), 1, cv2.LINE_AA)
    return page


def main():
    page = make_page()
    desk = cv2.resize(load("board.jpg"), (1200, 900))
    desk = cv2.GaussianBlur(desk, (0, 0), 3)
    desk = cv2.convertScaleAbs(desk, alpha=0.6, beta=10)   # darker wood-like backdrop
    ph, pw = page.shape[:2]
    corners = np.float32([[300, 120], [880, 190], [930, 820], [230, 760]])  # TL, TR, BR, BL
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), corners)
    warped = cv2.warpPerspective(page, H, (1200, 900))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), H, (1200, 900))
    photo = desk.copy()
    photo[mask > 0] = warped[mask > 0]
    # uneven lighting: bright top-left, shadow bottom-right
    yy, xx = np.mgrid[0:900, 0:1200].astype(np.float32)
    light = 1.15 - 0.45 * (xx / 1200 + yy / 900) / 2
    photo = np.clip(photo.astype(np.float32) * light[..., None], 0, 255)
    photo += np.random.default_rng(0).normal(0, 4, photo.shape)
    photo = cv2.GaussianBlur(np.clip(photo, 0, 255).astype(np.uint8), (3, 3), 0)
    out = DATA / "document_photo.jpg"
    cv2.imwrite(str(out), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out}  true corners (TL, TR, BR, BL): {corners.astype(int).tolist()}")


if __name__ == "__main__":
    main()
