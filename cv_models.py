"""Pre-trained DNN models used by topic 15 and the projects, with their pre/post-processing.

All three models are Google MediaPipe models (Apache-2.0) in TFLite format, which
``cv2.dnn`` reads directly on OpenCV >= 4.8 (including OpenCV 5):

* BlazeFace short-range face detector (230 KB, bundled in ``models/``)
* EfficientDet-Lite0 object detector, 80 COCO classes (14 MB, downloaded on first use)
* EfficientNet-Lite0 image classifier, 1000 ImageNet classes (18 MB, downloaded on first use)

The networks output raw tensors; turning them into boxes (anchor decoding + NMS)
is written out here in NumPy so you can see what a detection "head" actually does.
"""

from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"

MODEL_URLS = {
    "blaze_face_short_range.tflite":
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/"
        "blaze_face_short_range.tflite",
    "efficientdet_lite0.tflite":
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/"
        "efficientdet_lite0.tflite",
    "efficientnet_lite0.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/float32/latest/"
        "efficientnet_lite0.tflite",
    # .task files are zip bundles holding several .tflite networks (see ensure_task_member)
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
        "hand_landmarker.task",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/"
        "face_landmarker.task",
}


def ensure_model(name: str) -> Path:
    """Return the local path of a model, downloading it into ``models/`` if missing."""
    path = MODELS / name
    if path.exists() and path.stat().st_size > 1000:
        return path
    url = MODEL_URLS[name]
    MODELS.mkdir(exist_ok=True)
    print(f"[download] {name} from {url.split('/')[2]} ...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
    except OSError as exc:  # no internet, proxy, etc.
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {name}: {exc}. Run models/download_models.py "
                           f"on a machine with internet access or copy the file into {MODELS}.") from exc
    tmp.replace(path)
    return path


def ensure_task_member(task: str, member: str) -> Path:
    """Extract one network from a MediaPipe .task bundle (a zip), downloading the bundle if needed."""
    out = MODELS / Path(task).stem / member
    if out.exists():
        return out
    with zipfile.ZipFile(ensure_model(task)) as z:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(z.read(member))
    return out


def embedded_labels(model_path: Path) -> list[str]:
    """MediaPipe .tflite files carry their label list in a zip appended to the model."""
    with zipfile.ZipFile(model_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".txt"))
        return z.read(name).decode().strip().split("\n")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio and pad to size x size. Returns (img, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = cv2.copyMakeBorder(resized, pad_y, size - nh - pad_y, pad_x, size - nw - pad_x,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return out, scale, pad_x, pad_y


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x, y, w, h in image pixels
    score: float
    label: str = ""
    keypoints: np.ndarray | None = None  # (k, 2) pixels, BlazeFace only


# --------------------------------------------------------------------------- BlazeFace
class BlazeFace:
    """Short-range face detector (faces within ~2 m of the camera, like a webcam)."""

    SIZE = 128
    KEYPOINTS = ["right eye", "left eye", "nose", "mouth", "right ear", "left ear"]

    def __init__(self, score_threshold: float = 0.6, nms_threshold: float = 0.3):
        self.net = cv2.dnn.readNet(str(ensure_model("blaze_face_short_range.tflite")))
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.anchors = self._anchors()

    @staticmethod
    def _anchors() -> np.ndarray:
        # SSD anchors: 16x16 grid with 2 anchors per cell (stride 8) + 8x8 grid with 6 (stride 16) = 896
        anchors = []
        for stride, per_cell in ((8, 2), (16, 6)):
            g = BlazeFace.SIZE // stride
            for y in range(g):
                for x in range(g):
                    anchors += [((x + 0.5) / g, (y + 0.5) / g)] * per_cell
        return np.array(anchors, np.float32)

    def detect(self, img: np.ndarray) -> list[Detection]:
        square, scale, px, py = letterbox(img, self.SIZE)
        # RGB, scaled to [-1, 1], NCHW
        blob = cv2.dnn.blobFromImage(square, 1 / 127.5, (self.SIZE, self.SIZE), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        reg, cls = self.net.forward(["regressors", "classificators"])
        reg, scores = reg.reshape(-1, 16), _sigmoid(cls.reshape(-1))
        keep = scores > self.score_threshold
        if not keep.any():
            return []
        reg, scores, anc = reg[keep], scores[keep], self.anchors[keep]
        s = float(self.SIZE)
        cx = reg[:, 0] / s + anc[:, 0]
        cy = reg[:, 1] / s + anc[:, 1]
        w, h = reg[:, 2] / s, reg[:, 3] / s
        kps = reg[:, 4:].reshape(-1, 6, 2) / s + anc[:, None, :]

        def to_img(xn, yn):  # normalised square coords -> original image pixels
            return (xn * s - px) / scale, (yn * s - py) / scale

        x0, y0 = to_img(cx - w / 2, cy - h / 2)
        boxes = np.stack([x0, y0, w * s / scale, h * s / scale], 1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.score_threshold, self.nms_threshold)
        out = []
        for i in np.array(idx).flatten():
            kx, ky = to_img(kps[i, :, 0], kps[i, :, 1])
            out.append(Detection(tuple(int(v) for v in boxes[i]), float(scores[i]), "face", np.stack([kx, ky], 1)))
        return out


# --------------------------------------------------------------------------- EfficientDet
class EfficientDetLite0:
    """80-class COCO object detector. Outputs raw anchor regressions, decoded below."""

    SIZE = 320

    def __init__(self, score_threshold: float = 0.4, nms_threshold: float = 0.5):
        path = ensure_model("efficientdet_lite0.tflite")
        self.net = cv2.dnn.readNet(str(path))
        self.labels = embedded_labels(path)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.anchors = self._anchors()

    @classmethod
    def _anchors(cls) -> np.ndarray:
        # Levels P3..P7 (strides 8..128), 3 scales x 3 aspect ratios per cell, anchor scale 3 -> 19206 anchors
        out = []
        for level in range(3, 8):
            stride = 2 ** level
            g = int(np.ceil(cls.SIZE / stride))
            for y in range(g):
                for x in range(g):
                    for octave in (0, 1 / 3, 2 / 3):
                        for ratio in (1.0, 2.0, 0.5):
                            base = 3.0 * stride * 2 ** octave
                            out.append(((x + 0.5) * stride, (y + 0.5) * stride,
                                        base * np.sqrt(ratio), base / np.sqrt(ratio)))
        return np.array(out, np.float32)

    def detect(self, img: np.ndarray) -> list[Detection]:
        H, W = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, 1 / 127.5, (self.SIZE, self.SIZE), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        a, b = self.net.forward(self.net.getUnconnectedOutLayersNames())
        scores, deltas = (a, b) if a.shape[-1] != 4 else (b, a)
        scores, deltas = scores.reshape(-1, scores.shape[-1]), deltas.reshape(-1, 4)
        class_ids, conf = scores.argmax(1), scores.max(1)  # scores are already sigmoid-ed
        keep = np.where(conf > self.score_threshold)[0]
        if len(keep) == 0:
            return []
        ty, tx, th, tw = deltas[keep].T
        ax, ay, aw, ah = self.anchors[keep].T
        cx, cy = tx * aw + ax, ty * ah + ay
        w, h = np.exp(tw) * aw, np.exp(th) * ah
        sx, sy = W / self.SIZE, H / self.SIZE
        boxes = np.stack([(cx - w / 2) * sx, (cy - h / 2) * sy, w * sx, h * sy], 1)
        # class-aware NMS: offset boxes per class so different classes never suppress each other
        offset = class_ids[keep][:, None] * (W + H)
        nms_boxes = boxes.copy()
        nms_boxes[:, :2] += offset
        idx = cv2.dnn.NMSBoxes(nms_boxes.tolist(), conf[keep].tolist(), self.score_threshold, self.nms_threshold)
        out = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = boxes[i]
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + bw)), min(H, int(y + bh))
            out.append(Detection((x0, y0, x1 - x0, y1 - y0), float(conf[keep][i]), self.labels[class_ids[keep][i]]))
        return sorted(out, key=lambda d: -d.score)


# --------------------------------------------------------------------------- EfficientNet
class EfficientNetLite0:
    """ImageNet classifier (224x224 input, softmax over 1000 classes)."""

    SIZE = 224

    def __init__(self):
        path = ensure_model("efficientnet_lite0.tflite")
        self.net = cv2.dnn.readNet(str(path))
        self.labels = embedded_labels(path)

    def classify(self, img: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        # centre crop to a square, then resize - the usual ImageNet evaluation transform
        h, w = img.shape[:2]
        s = min(h, w)
        crop = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (self.SIZE, self.SIZE), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        probs = self.net.forward().reshape(-1)
        top = np.argsort(-probs)[:top_k]
        return [(self.labels[i], float(probs[i])) for i in top]


def draw_detections(img: np.ndarray, detections: list[Detection], color=(0, 200, 0)) -> np.ndarray:
    for d in detections:
        x, y, w, h = d.box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        text = f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x, max(0, y - th - 6)), (x + tw + 4, max(th + 6, y)), color, -1)
        cv2.putText(img, text, (x + 2, max(th + 2, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        if d.keypoints is not None:
            for kx, ky in d.keypoints:
                cv2.circle(img, (int(kx), int(ky)), 3, (0, 0, 255), -1)
    return img
