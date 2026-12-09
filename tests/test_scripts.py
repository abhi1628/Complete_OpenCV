"""Run every lesson script and project headless and check it exits cleanly.

    pytest -q                       # all scripts (about 3-4 minutes)
    pytest -q -k "05_thresholding"  # one topic

Each script runs in a subprocess with CV_HEADLESS=1 (windows become PNG files under outputs/)
and CV_MAX_FRAMES limiting video loops. Scripts that need a downloadable DNN model are skipped,
not failed, when the machine has no internet access.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LESSONS = sorted(p for p in ROOT.glob("[0-9][0-9]_*/[0-9][0-9]_*.py"))
PROJECTS = {
    "document_scanner": ["scanner.py"],
    "motion_surveillance": ["surveillance.py", "--max-frames", "120"],
    "panorama_stitcher": ["panorama.py"],
    "face_privacy_filter": ["privacy.py"],
    "ar_marker_overlay": ["ar_overlay.py"],
    "people_counter": ["people_counter.py", "--max-frames", "60"],
}


def run(script: Path, *args: str, timeout: int = 240) -> subprocess.CompletedProcess:
    env = {**os.environ, "CV_HEADLESS": "1", "CV_MAX_FRAMES": "40", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, str(script), *args], cwd=script.parent, env=env,
                          capture_output=True, text=True, timeout=timeout)


def check(proc: subprocess.CompletedProcess, name: str) -> None:
    if proc.returncode != 0 and "Could not download" in proc.stderr:
        pytest.skip(f"{name}: model download not possible here")
    assert proc.returncode == 0, f"{name} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"


@pytest.mark.parametrize("script", LESSONS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_lesson(script: Path):
    check(run(script), script.name)


@pytest.mark.parametrize("project", sorted(PROJECTS))
def test_project(project: str):
    script, *args = PROJECTS[project]
    check(run(ROOT / "projects" / project / script, *args, timeout=400), project)


def test_document_scanner_finds_true_corners():
    """The bundled photo was rendered with known page corners; the scanner must land within 1% of them."""
    sys.path.insert(0, str(ROOT / "projects" / "document_scanner"))
    import cv2
    import numpy as np
    from scanner import find_page

    img = cv2.imread(str(ROOT / "data" / "document_photo.jpg"))
    corners, _ = find_page(img)
    truth = np.array([[300, 120], [880, 190], [930, 820], [230, 760]], np.float32)
    assert np.abs(corners - truth).max() < 0.01 * max(img.shape[:2])
