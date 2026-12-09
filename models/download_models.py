"""Download the DNN models used by topic 15 and the projects into this folder.

    python models/download_models.py

The scripts also download what they need on first use; run this ahead of time when you will be offline.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_models import MODEL_URLS, ensure_model

for name in MODEL_URLS:
    path = ensure_model(name)
    print(f"{name:32s} {path.stat().st_size / 1e6:6.1f} MB  ok")
