"""Hand landmarks (21 points) and face mesh (478 points) with plain cv2.dnn - no mediapipe package.

Both are the two-stage pipelines MediaPipe uses, rebuilt step by step:

    detector (palm / face) -> rotated square crop around it -> landmark network -> map points back

* Hands: palm detector (192x192, 2016 anchors, 7 keypoints) + hand landmark model (224x224 crop,
  21 x/y/z points, hand-presence and handedness scores). In video, the crop for the next frame is
  taken from the current landmarks, so the palm detector only runs when a hand is lost or missing.
* Faces: BlazeFace (cv_models.BlazeFace) + face landmark model (256x256 crop, 478 points incl. irises).

Models come from MediaPipe's hand_landmarker.task / face_landmarker.task bundles (Apache-2.0),
downloaded on first use and unpacked into models/.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cv_models import BlazeFace, _sigmoid, ensure_task_member, letterbox

# --------------------------------------------------------------------------- geometry helpers


def _rotated_crop(img: np.ndarray, cx: float, cy: float, size: float, angle: float, out: int):
    """Crop a size x size square centred at (cx, cy), rotated by `angle` (radians, CCW), resized to out x out.

    Returns the crop and the 2x3 matrix that maps image -> crop coordinates.
    """
    M = cv2.getRotationMatrix2D((cx, cy), np.degrees(angle), out / size)
    M[0, 2] += out / 2 - cx
    M[1, 2] += out / 2 - cy
    crop = cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return crop, M


def _to_image(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Map crop coordinates back to the image with the inverse of M."""
    Mi = cv2.invertAffineTransform(M)
    return points @ Mi[:, :2].T + Mi[:, 2]


def _ssd_anchors(size: int, layout: tuple[tuple[int, int], ...]) -> np.ndarray:
    anchors = []
    for stride, per_cell in layout:
        g = size // stride
        for y in range(g):
            for x in range(g):
                anchors += [((x + 0.5) / g, (y + 0.5) / g)] * per_cell
    return np.array(anchors, np.float32)


# --------------------------------------------------------------------------- hands
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


@dataclass
class Hand:
    landmarks: np.ndarray        # (21, 2) pixel coordinates
    depth: np.ndarray            # (21,) relative z (smaller = closer to the camera), crop pixels
    handedness: str              # "Left" or "Right" (MediaPipe convention: as seen in a mirrored selfie view)
    handedness_score: float      # probability of "Right"
    presence: float              # probability that the crop really contains a hand

    @property
    def box(self) -> tuple[int, int, int, int]:
        x, y, w, h = cv2.boundingRect(self.landmarks.astype(np.float32))
        return x, y, w, h

    def fingers_up(self) -> list[bool]:
        """Which fingers are extended, from the landmark geometry (works for any hand rotation).

        Index..pinky: extended if the tip is farther from the wrist than its middle (PIP) joint.
        Thumb: extended if its tip is farther from the pinky's base than the thumb's IP joint is,
        i.e. it sticks out sideways instead of folding across the palm.
        """
        p = self.landmarks
        d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
        palm = d(0, 9)  # wrist to middle-finger base: scale reference
        thumb = d(4, 17) > d(3, 17) and d(4, 5) > 0.35 * palm
        others = [d(tip, 0) > d(tip - 2, 0) * 1.1 for tip in FINGER_TIPS[1:]]
        return [thumb, *others]

    def count_fingers(self) -> int:
        return sum(self.fingers_up())


class HandLandmarker:
    PALM_SIZE = 192
    LMK_SIZE = 224

    def __init__(self, max_hands: int = 2, palm_threshold: float = 0.5, presence_threshold: float = 0.5,
                 track: bool = True):
        self.palm_net = cv2.dnn.readNet(str(ensure_task_member("hand_landmarker.task", "hand_detector.tflite")))
        self.lmk_net = cv2.dnn.readNet(str(ensure_task_member("hand_landmarker.task",
                                                              "hand_landmarks_detector.tflite")))
        self.max_hands = max_hands
        self.palm_threshold = palm_threshold
        self.presence_threshold = presence_threshold
        self.track = track
        self.anchors = _ssd_anchors(self.PALM_SIZE, ((8, 2), (16, 6)))  # 24*24*2 + 12*12*6 = 2016
        self._rois: list[tuple[float, float, float, float]] = []    # (cx, cy, size, angle) from last frame

    # ---- stage 1: palm detection
    def detect_palms(self, img: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Return [(box xywh, score, 7 keypoints)] in image pixels."""
        s = float(self.PALM_SIZE)
        square, scale, px, py = letterbox(img, self.PALM_SIZE)
        self.palm_net.setInput(cv2.dnn.blobFromImage(square, 1 / 255.0, (self.PALM_SIZE, self.PALM_SIZE), swapRB=True))
        reg, cls = self.palm_net.forward(self.palm_net.getUnconnectedOutLayersNames())
        if reg.shape[-1] != 18:
            reg, cls = cls, reg
        reg, scores = reg.reshape(-1, 18), _sigmoid(cls.reshape(-1))
        keep = scores > self.palm_threshold
        if not keep.any():
            return []
        reg, scores, anc = reg[keep], scores[keep], self.anchors[keep]
        cx, cy = reg[:, 0] / s + anc[:, 0], reg[:, 1] / s + anc[:, 1]
        w, h = reg[:, 2] / s, reg[:, 3] / s
        kps = reg[:, 4:].reshape(-1, 7, 2) / s + anc[:, None, :]
        to_img = lambda xn, yn: ((xn * s - px) / scale, (yn * s - py) / scale)  # noqa: E731
        x0, y0 = to_img(cx - w / 2, cy - h / 2)
        boxes = np.stack([x0, y0, w * s / scale, h * s / scale], 1)
        idx = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.palm_threshold, 0.3)).flatten()
        out = []
        for i in idx[: self.max_hands]:
            kx, ky = to_img(kps[i, :, 0], kps[i, :, 1])
            out.append((boxes[i], float(scores[i]), np.stack([kx, ky], 1)))
        return out

    @staticmethod
    def _roi_from_palm(box, kps):
        # rotate so the wrist (kp 0) -> middle-finger base (kp 2) direction points up
        x, y, w, h = box
        dx, dy = kps[2] - kps[0]
        angle = np.pi / 2 + np.arctan2(dy, dx)   # 0 when the hand already points up
        size = max(w, h)
        # shift the centre half a palm towards the fingers, then enlarge to cover the whole hand
        cx = x + w / 2 + 0.5 * size * np.sin(angle)
        cy = y + h / 2 - 0.5 * size * np.cos(angle)
        return cx, cy, size * 2.6, angle

    # palm and lower finger joints only: fingertips would make the box jump as fingers open and close
    ROI_POINTS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]

    @classmethod
    def _roi_from_landmarks(cls, pts):
        dx, dy = pts[9] - pts[0]
        pts = pts[cls.ROI_POINTS]
        angle = np.pi / 2 + np.arctan2(dy, dx)
        centre = pts.mean(0)
        M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), np.degrees(angle), 1.0)
        r = pts @ M[:, :2].T + M[:, 2]            # landmarks in the hand's upright frame
        lo, hi = r.min(0), r.max(0)
        cx, cy = _to_image(((lo + hi) / 2)[None], M)[0]
        size = float(max(hi - lo)) * 2.0
        # shift slightly towards the fingers, like MediaPipe's landmarks-to-ROI step
        cx += 0.1 * size * np.sin(angle)
        cy -= 0.1 * size * np.cos(angle)
        return cx, cy, size, angle

    # ---- stage 2: landmarks in a rotated crop
    def _landmarks(self, img, roi) -> Hand | None:
        cx, cy, size, angle = roi
        crop, M = _rotated_crop(img, cx, cy, size, angle, self.LMK_SIZE)
        self.lmk_net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255.0, (self.LMK_SIZE, self.LMK_SIZE), swapRB=True))
        names = self.lmk_net.getUnconnectedOutLayersNames()
        outs = dict(zip(names, self.lmk_net.forward(names)))
        flat = sorted(outs.items())  # Identity: 63 landmarks, _1 presence, _2 handedness, _3 world landmarks
        pts = flat[0][1].reshape(21, 3)
        presence = float(flat[1][1].ravel()[0])
        right = float(flat[2][1].ravel()[0])
        if presence < self.presence_threshold:
            return None
        xy = _to_image(pts[:, :2], M)
        return Hand(xy, pts[:, 2], "Right" if right > 0.5 else "Left", right, presence)

    def detect(self, img: np.ndarray) -> list[Hand]:
        hands: list[Hand] = []
        if self.track:
            for roi in self._rois:
                h = self._landmarks(img, roi)
                if h is not None:
                    hands.append(h)
        if len(hands) < self.max_hands:   # look for (more) hands with the palm detector
            for box, _, kps in self.detect_palms(img):
                cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                if any(cv2.pointPolygonTest(cv2.convexHull(h.landmarks.astype(np.float32)), (float(cx), float(cy)),
                                            False) >= 0 for h in hands):
                    continue  # already tracked
                h = self._landmarks(img, self._roi_from_palm(box, kps))
                if h is not None:
                    hands.append(h)
                if len(hands) >= self.max_hands:
                    break
        self._rois = [self._roi_from_landmarks(h.landmarks) for h in hands] if self.track else []
        return hands

    def reset(self):
        self._rois = []


def draw_hand(img: np.ndarray, hand: Hand, color=(0, 255, 0), label: bool = True) -> np.ndarray:
    pts = hand.landmarks.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, tuple(p), 5 if i in FINGER_TIPS else 3, (0, 0, 255) if i in FINGER_TIPS else (255, 255, 255),
                   -1, cv2.LINE_AA)
    if label:
        x, y, _, _ = hand.box
        conf = hand.handedness_score if hand.handedness == "Right" else 1 - hand.handedness_score
        cv2.putText(img, f"{hand.handedness} {conf:.2f}", (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


# --------------------------------------------------------------------------- face mesh
# Landmark indices used by the face scripts (MediaPipe face mesh numbering)
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]   # p1..p6 for the eye aspect ratio
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
MOUTH_INNER = (13, 14)                            # upper / lower inner lip
MOUTH_CORNERS = (78, 308)
POSE_POINTS = [1, 152, 263, 33, 291, 61]         # nose tip, chin, eye corners, mouth corners
RIGHT_IRIS, LEFT_IRIS = 468, 473                  # iris centres (points 468-477 are the irises)


@dataclass
class Face:
    landmarks: np.ndarray   # (478, 2) pixel coordinates
    depth: np.ndarray       # (478,) relative z
    box: tuple[int, int, int, int]
    score: float


class FaceMesh:
    SIZE = 256

    def __init__(self, score_threshold: float = 0.5):
        self.detector = BlazeFace(score_threshold=score_threshold)
        self.net = cv2.dnn.readNet(str(ensure_task_member("face_landmarker.task", "face_landmarks_detector.tflite")))

    def landmarks_in(self, img: np.ndarray, box, right_eye, left_eye) -> np.ndarray:
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        # rotate so the eyes are horizontal, crop 1.5x the face box
        angle = np.arctan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0])
        crop, M = _rotated_crop(img, cx, cy, max(w, h) * 1.5, -angle, self.SIZE)
        self.net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255.0, (self.SIZE, self.SIZE), swapRB=True))
        names = self.net.getUnconnectedOutLayersNames()
        outs = dict(zip(names, self.net.forward(names)))
        pts = next(v for v in outs.values() if v.size == 478 * 3).reshape(478, 3)
        return np.column_stack([_to_image(pts[:, :2], M), pts[:, 2]])

    def detect(self, img: np.ndarray) -> list[Face]:
        faces = []
        for d in self.detector.detect(img):
            pts = self.landmarks_in(img, d.box, d.keypoints[0], d.keypoints[1])
            faces.append(Face(pts[:, :2], pts[:, 2], d.box, d.score))
        return faces


def eye_aspect_ratio(pts: np.ndarray, idx: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|): about 0.25-0.35 open, below ~0.18 closed."""
    p = pts[idx]
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3])))


def mouth_open_ratio(pts: np.ndarray) -> float:
    gap = np.linalg.norm(pts[MOUTH_INNER[0]] - pts[MOUTH_INNER[1]])
    width = np.linalg.norm(pts[MOUTH_CORNERS[0]] - pts[MOUTH_CORNERS[1]])
    return float(gap / width)


def head_pose(pts: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Yaw, pitch, roll in degrees from 6 landmarks and a generic 3-D face model (solvePnP)."""
    model = np.array([[0.0, 0.0, 0.0], [0.0, -63.6, -12.5], [43.3, 32.7, -26.0], [-43.3, 32.7, -26.0],
                      [28.9, -28.9, -24.1], [-28.9, -28.9, -24.1]])  # mm, nose tip at the origin, y up
    image_pts = pts[POSE_POINTS].astype(np.float64)
    w, h = image_size
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)  # focal length ~ image width
    # model: y up, z towards the viewer; camera: y down, z away. (x, -y, -z) is a proper 180-degree rotation
    # start from a frontal face at the distance implied by the eye-corner spacing (86.6 mm), so the
    # iterative solver does not settle in the mirrored solution
    z = w * 86.6 / max(np.linalg.norm(image_pts[2] - image_pts[3]), 1.0)
    rvec0 = np.zeros((3, 1))
    tvec0 = np.array([[(image_pts[0, 0] - w / 2) * z / w], [(image_pts[0, 1] - h / 2) * z / w], [z]])
    ok, rvec, tvec = cv2.solvePnP(model * [1, -1, -1], image_pts, K, np.zeros(4), rvec0, tvec0,
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll, rvec, tvec


def delaunay_triangles(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Delaunay triangulation of points (N, 2) as an (M, 3) array of point indices."""
    w, h = size
    subdiv = cv2.Subdiv2D((-1, -1, w + 2, h + 2))
    pts = np.clip(points, 0, [w - 1, h - 1]).astype(np.float32)
    lookup = {}
    for i, (x, y) in enumerate(pts):
        key = (round(float(x), 2), round(float(y), 2))
        if key in lookup:
            continue
        lookup[key] = i
        subdiv.insert((float(x), float(y)))
    tris = []
    for t in subdiv.getTriangleList().reshape(-1, 3, 2):
        idx = [lookup.get((round(float(x), 2), round(float(y), 2))) for x, y in t]
        if None not in idx:
            tris.append(idx)
    return np.array(tris, np.int32)
