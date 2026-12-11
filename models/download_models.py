"""Download the DNN models used by topic 15 and the projects into this folder.

    python models/download_models.py

The scripts also download what they need on first use; run this ahead of time when you will be offline.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_models import MODEL_URLS, ensure_model, ensure_task_member

for name in MODEL_URLS:
    path = ensure_model(name)
    print(f"{name:32s} {path.stat().st_size / 1e6:6.1f} MB  ok")

# the landmark pipelines read single models out of the .task bundles
for task, member in [("hand_landmarker.task", "hand_detector.tflite"),
                     ("hand_landmarker.task", "hand_landmarks_detector.tflite"),
                     ("face_landmarker.task", "face_landmarks_detector.tflite")]:
    print(f"  extracted {ensure_task_member(task, member).relative_to(Path(__file__).parent)}")
