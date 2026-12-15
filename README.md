# Complete OpenCV

A structured course in computer vision with OpenCV and Python: 18 topics, each with a theory
README and runnable scripts, followed by twelve projects. Every script runs on a desktop
(windows with `cv2.imshow`) or headless on a server, where results are written to `outputs/`.

Tested on Python 3.10-3.13 with OpenCV 4.10, 4.13 and 5.1.

## Setup

```bash
git clone https://github.com/abhi1628/Complete_OpenCV.git
cd Complete_OpenCV
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 01_getting_started/01_reading_image.py
```

Use `opencv-contrib-python-headless` instead of `opencv-contrib-python` on a server, and never
install both. Webcam scripts fall back to `data/video/vtest.mp4` when no camera is available.

| Environment variable | Effect |
|---|---|
| `CV_HEADLESS=1` | never open windows; save every `show()` to `outputs/<script>/` |
| `CV_MAX_FRAMES=100` | stop video loops after 100 frames |

## Topics

| # | Topic | Covers |
|---|---|---|
| 01 | [Getting started](01_getting_started/) | images as NumPy arrays, read/write/show, alpha channel, video I/O |
| 02 | [Image basics](02_image_basics/) | pixels and ROIs, channels, drawing, saturating arithmetic, gamma, masks, borders |
| 03 | [Colour spaces](03_color_spaces/) | gray, RGB, HSV, Lab, YCrCb, HSV colour segmentation |
| 04 | [Geometric transforms](04_geometric_transforms/) | resizing and interpolation, affine and perspective warps, pyramids and blending |
| 05 | [Thresholding](05_thresholding/) | threshold types, Otsu (also in NumPy), Triangle, adaptive |
| 06 | [Filtering](06_filtering/) | convolution kernels, blur/median/bilateral, denoising with PSNR, Fourier filtering |
| 07 | [Morphology](07_morphology/) | erode, dilate, open, close, gradient, top/black-hat, line extraction |
| 08 | [Edges and gradients](08_edges_and_gradients/) | Sobel, Scharr, Laplacian, Canny (re-implemented stage by stage) |
| 09 | [Contours and shapes](09_contours_and_shapes/) | hierarchy, moments, shape features, polygon approximation, Hu-moment matching |
| 10 | [Histograms](10_histograms/) | calcHist, equalisation, CLAHE, comparison metrics, back projection |
| 11 | [Hough and template matching](11_hough_and_template_matching/) | lines, circles, single and multi-object template matching with NMS |
| 12 | [Features and matching](12_feature_detection_and_matching/) | Harris, Shi-Tomasi, FAST, ORB, SIFT, AKAZE, FLANN, ratio test, RANSAC homography |
| 13 | [Segmentation](13_segmentation/) | k-means, watershed with distance transform, GrabCut, flood fill |
| 14 | [Video analysis](14_video_analysis/) | frame differencing, MOG2/KNN, Lucas-Kanade, Farneback, CamShift, MIL/KCF/CSRT |
| 15 | [Object detection](15_object_detection/) | Haar cascades, HOG people, QR, ArUco, `cv2.dnn` classification, detection and faces |
| 16 | [Calibration and 3-D](16_camera_calibration_and_3d/) | pinhole model, calibration, undistortion, solvePnP, stereo disparity |
| 17 | [Computational photography](17_computational_photography/) | inpainting, Poisson cloning, stylization, exposure fusion |
| 18 | [Machine learning](18_machine_learning/) | kNN and SVM on digits, HOG features, PCA orientation |

## Projects

| Project | What it does | Techniques |
|---|---|---|
| [Document scanner](projects/document_scanner/) | photo of a page -> flat black-and-white scan | Otsu mask, contour approximation, homography, illumination flattening |
| [Motion surveillance](projects/motion_surveillance/) | logs motion events with snapshots, CSV and heatmap | MOG2, morphology, event hysteresis, video writing |
| [Panorama stitcher](projects/panorama_stitcher/) | stitches overlapping photos, compared with `cv2.Stitcher` | SIFT, ratio test, RANSAC, chained homographies, feather blending |
| [Face privacy filter](projects/face_privacy_filter/) | blurs or pixelates every face in photos and video | BlazeFace DNN + Haar, NMS, temporal smoothing |
| [AR marker overlay](projects/ar_marker_overlay/) | draws 3-D content on an ArUco board; 0.4 deg median pose error | ArUco, solvePnP (IPPE), projectPoints, plane homography rendering |
| [People counter](projects/people_counter/) | counts pedestrians crossing a line in each direction | EfficientDet via `cv2.dnn`, centroid tracking, line-crossing logic |
| [Hand tracking](projects/hand_tracking/) | 21 hand landmarks, left/right, finger counter, pinch volume control | palm SSD + landmark model in `cv2.dnn`, rotated crops, landmark tracking |
| [Gesture LED control](projects/gesture_led_control/) | fingers held up switch Arduino LEDs (simulated without a board) | finger counting, debouncing, Firmata |
| [Facial landmarks](projects/facial_landmarks/) | 478-point face mesh, blink counter, mouth and head pose | face alignment, eye aspect ratio, solvePnP |
| [Face morphing](projects/face_morphing/) | morphs one face into another | landmarks, Delaunay triangulation, piecewise affine warps |
| [Cascade classifiers](projects/cascade_classifiers/) | Haar and LBP cascades compared on faces, eyes, plates, bodies | Viola-Jones, detectMultiScale tuning, region-restricted search |
| [Emotion detection](projects/emotion_detection/) | labels faces with one of 7 expressions in photos and video | CNN trained on FER2013, Keras to ONNX conversion, `cv2.dnn` |

The last six come from separate repositories that were merged into this one (see [CHANGES.md](CHANGES.md)).

<p>
<img src="docs/images/document_scanner.jpg" width="49%">
<img src="docs/images/panorama.jpg" width="49%">
<img src="docs/images/ar_overlay.jpg" width="32%">
<img src="docs/images/people_counter.jpg" width="32%">
<img src="docs/images/surveillance_heatmap.jpg" width="32%">
<img src="docs/images/hand_tracking.jpg" width="98%">
<img src="docs/images/face_mesh.jpg" width="98%">
</p>

## Repository layout

```
Complete_OpenCV/
├── 01_getting_started/ ... 18_machine_learning/   topic folders: README.md + NN_name.py scripts
├── projects/                                      twelve projects, each with its own README
├── data/                                          sample images, videos, calibration and stitching sets
├── models/                                        DNN models (large ones download on first use)
├── docs/images/                                   result images used in the READMEs
├── cv_helpers.py                                  show/wait/load/open_video helpers, headless mode
├── cv_models.py                                   DNN pre/post-processing (anchors, NMS, labels)
├── cv_landmarks.py                                hand and face landmark pipelines on cv2.dnn
├── tests/test_scripts.py                          runs every script headless
├── CHANGES.md                                     what changed from the original scripts, bugs fixed
└── requirements.txt, pyproject.toml
```

## Tests

```bash
pip install opencv-contrib-python-headless numpy matplotlib pytest
pytest -q          # 114 tests, about 50 seconds once the DNN models are downloaded
```

`tests/test_scripts.py` runs all 86 lesson scripts and every project script in headless mode. It also
checks that the document scanner recovers the known page corners of the sample photo, that the hand
model counts the fingers and tells left from right on test photos, and that the face mesh gives a
sensible eye ratio and head pose on a frontal portrait, and that clear expressions get the right
emotion label.

## OpenCV 4 vs 5

OpenCV 5 moved Haar cascades, HOG, KCF/CSRT and AKAZE/BRISK to the contrib package and limited
`cv2.dnn` to ONNX and TFLite models. Installing `opencv-contrib-python` and using the helpers in
`cv_helpers.py` makes every script work on both versions. See [CHANGES.md](CHANGES.md).

## Licence

MIT, see [LICENSE](LICENSE). Sample data and models keep their own licences, listed in
[data/README.md](data/README.md) and [models/README.md](models/README.md).
