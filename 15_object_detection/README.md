# 15 Object detection: classical and deep learning

## Theory

### Viola-Jones Haar cascades (2001)

Haar-like features are differences of sums over adjacent rectangles, computed in constant time with
an **integral image**. AdaBoost selects a few thousand useful features and arranges them in a
**cascade** of increasingly strict stages: most background windows are rejected by the first cheap
stages, which makes it real-time on a CPU. `detectMultiScale` scans every position at every scale
(`scaleFactor`) and merges overlapping hits (`minNeighbors`). Fast and dependency-free, but frontal
faces only and many false positives. On OpenCV 5 `CascadeClassifier` is in the contrib package.

### HOG + linear SVM (2005)

Histograms of Oriented Gradients divide a 64x128 window into 8x8 cells, histogram gradient
orientations in each cell (9 bins) and normalise over 2x2 blocks: 3,780 numbers that describe shape
regardless of colour and lighting. A linear SVM scores each window. Still a good baseline for
upright pedestrians; people smaller than the window need upscaling.

### Codes and markers

QR codes and **ArUco** markers are designed to be found: a square with a black border, an internal
bit pattern with error correction, and known corner positions. Because the four corners of a marker of
known size are found precisely, markers also give the camera pose (topic 16 and
`projects/ar_marker_overlay`).

### Deep learning with `cv2.dnn`

`cv2.dnn` runs pre-trained networks on the CPU (or CUDA/OpenCL/OpenVINO backends) without PyTorch or
TensorFlow. The workflow is always:

1. `net = cv2.dnn.readNet(path)` - OpenCV 5 reads ONNX and TFLite (the 4.x Caffe/Darknet/TF importers
   are gone; export PyTorch models with `torch.onnx.export`).
2. `blob = cv2.dnn.blobFromImage(img, scale, size, mean, swapRB=True)` - resize, normalise and reorder
   to N x C x H x W exactly as the model was trained.
3. `net.setInput(blob); out = net.forward(output_names)`.
4. **Post-process**: the raw outputs of a detector are thousands of anchor offsets and class scores.
   Decode them into boxes, drop low scores and run non-maximum suppression (`cv2.dnn.NMSBoxes`).

`cv_models.py` (repository root) contains this post-processing for three MediaPipe models:

| Model | Input | Output | Used in |
|---|---|---|---|
| BlazeFace short-range | 128x128, [-1, 1] | 896 anchors x (box + 6 landmarks), scores | `07_dnn_face_detection.py`, face privacy project |
| EfficientDet-Lite0 | 320x320, [-1, 1] | 19,206 anchors x 4 offsets, 90 class scores | `06_dnn_object_detection.py`, people counter |
| EfficientNet-Lite0 | 224x224, [-1, 1] | 1000 softmax probabilities | `05_dnn_image_classification.py` |

**Non-maximum suppression**: sort boxes by score, keep the best, discard others that overlap it by more
than an IoU threshold (`IoU = intersection / union`), repeat.

## Scripts

| Script | What it shows |
|---|---|
| `01_haar_cascade_faces.py` | faces and eyes on a poster (14 faces) and a portrait |
| `02_hog_people_detector.py` | HOG pedestrians on three frames of the sample video |
| `03_qr_and_barcodes.py` | generate a QR code, warp it into a photo, detect and decode it |
| `04_aruco_markers.py` | generate a marker sheet, detect IDs after a perspective warp |
| `05_dnn_image_classification.py` | top-3 ImageNet classes (downloads 18 MB once) |
| `06_dnn_object_detection.py` | COCO objects with decoded anchors + NMS (downloads 14 MB once) |
| `07_dnn_face_detection.py` | BlazeFace boxes and landmarks on a photo and on video/webcam |
