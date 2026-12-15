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
PROJECTS = [  # folder, script, arguments
    ("document_scanner", "scanner.py"),
    ("motion_surveillance", "surveillance.py", "--max-frames", "120"),
    ("panorama_stitcher", "panorama.py"),
    ("face_privacy_filter", "privacy.py"),
    ("face_privacy_filter", "faceblur.py"),
    ("ar_marker_overlay", "ar_overlay.py"),
    ("people_counter", "people_counter.py", "--max-frames", "60"),
    ("hand_tracking", "track_hands.py"),
    ("hand_tracking", "track_hands.py", "--image", "../../data/hands/left_hands.jpg"),
    ("hand_tracking", "finger_counter.py"),
    ("hand_tracking", "volume_control.py"),
    ("gesture_led_control", "led_control.py", "--port", "NO_SUCH_PORT"),
    ("facial_landmarks", "face_mesh.py"),
    ("facial_landmarks", "face_mesh.py", "--image"),
    ("face_morphing", "morph.py", "--frames", "6"),
    ("face_morphing", "morph_affine.py", "--frames", "6"),
    ("cascade_classifiers", "run_cascades.py"),
    ("emotion_detection", "emotion.py"),
    ("emotion_detection", "emotion.py", "--image"),
]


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


@pytest.mark.parametrize("job", PROJECTS, ids=lambda j: " ".join(j))
def test_project(job: tuple[str, ...]):
    project, script, *args = job
    check(run(ROOT / "projects" / project / script, *args, timeout=400), f"{project}/{script}")


def _models_or_skip():
    sys.path.insert(0, str(ROOT))
    try:
        import cv_landmarks
        return cv_landmarks
    except Exception as exc:  # no internet for the first model download
        pytest.skip(f"landmark models not available: {exc}")


@pytest.mark.parametrize("image, fingers", [("fist", 0), ("pointing_up", 1), ("victory", 2), ("thumb_up", 1)])
def test_finger_count(image: str, fingers: int):
    import cv2

    lm = _models_or_skip()
    try:
        tracker = lm.HandLandmarker(max_hands=1, track=False)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    hands = tracker.detect(cv2.imread(str(ROOT / "data" / "hands" / f"{image}.jpg")))
    assert len(hands) == 1 and hands[0].count_fingers() == fingers


@pytest.mark.parametrize("image, side", [("left_hands", "Left"), ("right_hands", "Right")])
def test_handedness(image: str, side: str):
    import cv2

    lm = _models_or_skip()
    try:
        tracker = lm.HandLandmarker(max_hands=2, track=False)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    hands = tracker.detect(cv2.imread(str(ROOT / "data" / "hands" / f"{image}.jpg")))
    assert hands and all(h.handedness == side for h in hands)


def test_face_mesh_eye_ratio_and_pose():
    """A frontal, open-eyed portrait: EAR in the open range and the head roughly facing the camera."""
    import cv2

    lm = _models_or_skip()
    try:
        mesh = lm.FaceMesh()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    img = cv2.imread(str(ROOT / "data" / "faces" / "daniel.jpg"))
    (face,) = mesh.detect(img)
    assert face.landmarks.shape == (478, 2)
    assert 0.2 < lm.eye_aspect_ratio(face.landmarks, lm.RIGHT_EYE_EAR) < 0.45
    yaw, pitch, roll, *_ = lm.head_pose(face.landmarks, (img.shape[1], img.shape[0]))
    assert max(abs(yaw), abs(roll)) < 15 and abs(pitch) < 25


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


def test_emotion_on_test_photos():
    """Clear expressions in the bundled photos must get the right label."""
    import cv2

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "projects" / "emotion_detection"))
    from emotion import EMOTIONS, EmotionClassifier, FaceDetector

    detector, classifier = FaceDetector("dnn"), EmotionClassifier()
    for name, expected in [("emotions/test_1.jpg", "Happy"), ("emotions/test_3.jpg", "Angry"),
                           ("faces/ledger.jpg", "Happy")]:
        img = cv2.imread(str(ROOT / "data" / name))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        (box,) = detector(img, gray)
        assert EMOTIONS[int(classifier(gray, box).argmax())] == expected, name
