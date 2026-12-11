"""Small helpers shared by every script in this repository.

The scripts are written to run in two modes:

* **GUI mode** (the default on a desktop with ``opencv-contrib-python``):
  ``show()`` opens a window and ``wait()`` waits for a key, as usual.
* **Headless mode** (CI, servers, ``opencv-*-headless`` wheels, or when
  ``CV_HEADLESS=1`` is set): ``show()`` writes the image to
  ``outputs/<script name>/<title>.png`` instead, and ``wait()`` returns at once.

Other helpers: ``load()`` fails loudly when an image is missing (``cv2.imread``
silently returns ``None``), ``open_video()`` falls back from the webcam to the
bundled sample video, and ``grid()`` builds labelled side-by-side comparisons.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SAMPLE_VIDEO = DATA / "video" / "vtest.mp4"
HANDS_VIDEO = DATA / "video" / "hands.mp4"
FACE_VIDEO = DATA / "video" / "megamind.mp4"

_gui_ok: bool | None = None


# --------------------------------------------------------------------------- modes
def is_headless() -> bool:
    """True when windows cannot (or should not) be opened."""
    global _gui_ok
    if os.environ.get("CV_HEADLESS", "") not in ("", "0"):
        return True
    if _gui_ok is None:
        no_display = sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )
        _gui_ok = not no_display and "highgui" not in _missing_modules()
    return not _gui_ok


def _missing_modules() -> set[str]:
    info = cv2.getBuildInformation()
    # Headless wheels report "GUI: NONE".
    m = re.search(r"GUI:\s*(\S+)", info)
    return {"highgui"} if (m and m.group(1).upper() == "NONE") else set()


def max_frames(default: int | None = None) -> int | None:
    """Frame limit for video loops; tests set CV_MAX_FRAMES to keep runs short."""
    value = os.environ.get("CV_MAX_FRAMES")
    return int(value) if value else default


# --------------------------------------------------------------------------- paths
def data_path(name: str | Path) -> Path:
    """Absolute path of a file in ``data/`` (accepts sub-paths like 'video/vtest.mp4')."""
    return DATA / name


def output_dir(script: str | None = None) -> Path:
    """``outputs/<script stem>/``, created on demand."""
    stem = Path(script or sys.argv[0] or "interactive").stem
    path = OUTPUTS / stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def load(name: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image from ``data/`` (or any absolute path) and fail with a clear error.

    ``cv2.imread`` returns ``None`` instead of raising when a path is wrong, which
    then crashes later with a confusing ``'NoneType' object has no attribute 'shape'``.
    """
    path = Path(name)
    if not path.is_absolute():
        path = DATA / path
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


# --------------------------------------------------------------------------- display
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "image"


def show(title: str, img: np.ndarray, save: bool | None = None) -> Path | None:
    """Show an image in a window, or save it under ``outputs/`` when headless.

    Pass ``save=True`` to always write a copy (useful for results you want to keep).
    """
    path = None
    if save or is_headless():
        path = output_dir() / f"{_slug(title)}.png"
        cv2.imwrite(str(path), img)
        print(f"[saved] {path.relative_to(ROOT)}")
    if not is_headless():
        cv2.imshow(title, img)
    return path


def show_frame(title: str, img: np.ndarray, index: int, save_every: int = 0) -> None:
    """Show a video frame. Headless: save only frame 1 (and every ``save_every`` frames)."""
    if not is_headless():
        cv2.imshow(title, img)
    elif index == 1 or (save_every and index % save_every == 0):
        suffix = "" if index == 1 else f"_{index:05d}"
        cv2.imwrite(str(output_dir() / f"{_slug(title)}{suffix}.png"), img)
        if index == 1:
            print(f"[saved] {(output_dir() / f'{_slug(title)}.png').relative_to(ROOT)}")


def wait(delay_ms: int = 0) -> int:
    """``cv2.waitKey`` that returns -1 immediately when headless."""
    if is_headless():
        return -1
    return cv2.waitKey(delay_ms) & 0xFF


def close() -> None:
    if not is_headless():
        cv2.destroyAllWindows()


def save(name: str, img: np.ndarray) -> Path:
    """Always write ``img`` to ``outputs/<script>/<name>`` and return the path."""
    path = output_dir() / name
    cv2.imwrite(str(path), img)
    print(f"[saved] {path.relative_to(ROOT)}")
    return path


# --------------------------------------------------------------------------- drawing
def to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert gray / float / BGRA images into displayable 8-bit BGR."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def label(img: np.ndarray, text: str, org: tuple[int, int] = (8, 8), scale: float = 0.6,
          color=(255, 255, 255), bg=(0, 0, 0)) -> np.ndarray:
    """Draw ``text`` with a filled background box (top-left corner at ``org``), in place."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y), (x + w + 8, y + h + base + 6), bg, -1)
    cv2.putText(img, text, (x + 4, y + h + 3), font, scale, color, 1, cv2.LINE_AA)
    return img


def grid(images: list[np.ndarray], titles: list[str] | None = None, cols: int = 3,
         cell_width: int = 320) -> np.ndarray:
    """Tile images (any size, gray or colour) into one labelled mosaic."""
    tiles = []
    for i, img in enumerate(images):
        img = to_bgr(img)
        h, w = img.shape[:2]
        tile = cv2.resize(img, (cell_width, max(1, round(h * cell_width / w))), interpolation=cv2.INTER_AREA)
        if titles:
            label(tile, titles[i])
        tiles.append(tile)
    cell_h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, cell_h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
             for t in tiles]
    blank = np.full_like(tiles[0], 40)
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [cv2.hconcat(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return cv2.vconcat(rows)


# --------------------------------------------------------------------------- video
def open_video(source: str | int | Path | None = None, fallback: str | Path = SAMPLE_VIDEO) -> cv2.VideoCapture:
    """Open a webcam, file or URL, falling back to a bundled sample video.

    ``source=None`` means "webcam 0 if there is a GUI, otherwise the fallback video".
    A camera index that fails to open also falls back, so every webcam demo still runs on a
    laptop without a camera or on a server. ``fallback`` defaults to data/video/vtest.mp4.
    """
    fallback = Path(fallback)
    if source is None:
        source = fallback if is_headless() else 0
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not cap.isOpened() or not cap.read()[0]:
        cap.release()
        what = f"camera {source}" if isinstance(source, int) else str(source)
        shown = fallback.relative_to(ROOT) if fallback.is_relative_to(ROOT) else fallback
        print(f"[info] could not open {what}, using {shown}")
        cap = cv2.VideoCapture(str(fallback))
        if not cap.isOpened():
            raise FileNotFoundError(f"Sample video missing: {fallback}")
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind the probe frame for files
    return cap


def is_live(cap: cv2.VideoCapture) -> bool:
    """True for a camera or stream (no known frame count) - used to mirror webcam frames like a selfie."""
    return cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0


class FPS:
    """Smoothed frames-per-second counter (the originals divided by zero on the first frame)."""

    def __init__(self, smoothing: float = 0.9):
        import time

        self._time = time.perf_counter
        self._last = None
        self.value = 0.0
        self.smoothing = smoothing

    def tick(self) -> float:
        now = self._time()
        if self._last is not None and now > self._last:
            inst = 1.0 / (now - self._last)
            self.value = inst if self.value == 0 else self.smoothing * self.value + (1 - self.smoothing) * inst
        self._last = now
        return self.value


def video_writer(path: str | Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """MP4 writer using the widely available 'mp4v' codec. ``size`` is (width, height)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


# --------------------------------------------------------------------------- compatibility
def opencv_major() -> int:
    return int(cv2.__version__.split(".")[0])


def create_feature(name: str):
    """Create a feature detector by name across OpenCV 4.x and 5.x.

    In OpenCV 5 some detectors (AKAZE, BRISK, KAZE) moved from the main
    namespace into ``cv2.xfeatures2d`` (contrib package).
    """
    factory = getattr(cv2, f"{name}_create", None)
    if factory is None and hasattr(cv2, "xfeatures2d"):
        factory = getattr(cv2.xfeatures2d, f"{name}_create", None)
    if factory is None:
        raise RuntimeError(f"{name} is not available; install opencv-contrib-python")
    return factory()


def haar_cascade(filename: str) -> cv2.CascadeClassifier:
    """Load one of the Haar cascades shipped with the opencv-python wheels."""
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("CascadeClassifier needs opencv-contrib-python on OpenCV 5")
    path = Path(cv2.data.haarcascades) / filename
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise FileNotFoundError(f"Cascade not found: {path}")
    return cascade
