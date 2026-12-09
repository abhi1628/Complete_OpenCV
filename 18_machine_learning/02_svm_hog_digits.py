"""Better features beat raw pixels: deskew + HOG-style gradient histograms + SVM (cv2.ml.SVM) on digits.

64 gradient features give higher accuracy than 400 raw pixel values, with a 6x smaller model input.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import load

SZ = 20
digits = load("digits.png", cv2.IMREAD_GRAYSCALE)
cells = np.array([np.hsplit(r, 100) for r in np.vsplit(digits, 50)]).reshape(-1, SZ, SZ)
labels = np.repeat(np.arange(10), 500)


def deskew(img):
    """Straighten slanted handwriting using second-order image moments."""
    m = cv2.moments(img)
    if abs(m["mu02"]) < 1e-2:
        return img.copy()
    skew = m["mu11"] / m["mu02"]
    M = np.float32([[1, skew, -0.5 * SZ * skew], [0, 1, 0]])
    return cv2.warpAffine(img, M, (SZ, SZ), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


def hog(img, bins=16):
    """Gradient-orientation histograms over 4 quadrants, weighted by magnitude -> 64 features."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    b = np.int32(bins * ang / (2 * np.pi)) % bins
    feats = [np.bincount(b[y:y + 10, x:x + 10].ravel(), mag[y:y + 10, x:x + 10].ravel(), bins)
             for y in (0, 10) for x in (0, 10)]
    h = np.hstack(feats).astype(np.float32)
    h = np.sqrt(h / (h.sum() + 1e-7))  # Hellinger kernel trick
    return h / (np.linalg.norm(h) + 1e-7)


rng = np.random.default_rng(0)
idx = rng.permutation(len(cells))
train, test = idx[:4000], idx[4000:]
results = {}
for name, feat in (("raw pixels", lambda c: c.reshape(-1).astype(np.float32) / 255),
                   ("HOG", hog), ("deskew + HOG", lambda c: hog(deskew(c)))):
    X = np.array([feat(c) for c in cells], np.float32)
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(2.67)
    svm.setGamma(5.383 if name != "raw pixels" else 0.02)
    svm.train(X[train], cv2.ml.ROW_SAMPLE, labels[train].astype(np.int32))
    pred = svm.predict(X[test])[1].ravel()
    results[name] = np.mean(pred == labels[test])
    print(f"SVM on {name:14s}: accuracy {results[name]:.2%}  ({X.shape[1]} features)")

pred_labels = pred.astype(int)
conf = np.zeros((10, 10), int)
for t, p in zip(labels[test], pred_labels):
    conf[t, p] += 1
print("confusion matrix (rows = true digit):")
print(conf)
