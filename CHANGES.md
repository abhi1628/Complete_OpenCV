# Changes

## 3.1.0 - Emotion_Detection merged in

| Old repository | New location |
|---|---|
| Emotion_Detection | `projects/emotion_detection/` (`emotion.py`, `convert_model.py`); model in `models/emotion_cnn.onnx`; test photos in `data/emotions/` |

- The Keras model `face_model.h5` was converted to ONNX (`convert_model.py`, output identical to
  within 3e-7), so inference runs in `cv2.dnn` and TensorFlow is no longer needed.
- Faces are cropped before classification. The notebooks resized whole photos to 48x48, so the
  model mostly saw background; with the crop, the shouting face in `test_3.jpg` is "Angry", not "Fear".
- Fixed: Windows model path in the webcam script; no check for a failed camera read; `model.predict`
  per face per frame; README class order (Neutral is last in FER2013) and its `/ 255` scaling
  (the model was trained on 0-255 values); "Natural" for "Neutral" in the notebooks.
- Added BlazeFace as the default detector (Haar still available), probability bars, smoothing of
  the label over frames, and a test that checks the labels of clear expressions.

## 3.0.0 - seven repositories merged in

Seven small repositories were folded into this one as projects. Each now has a README, runs without
a webcam (sample clip fallback) and headless, and is covered by the tests. The original code of each
is kept unchanged in the project's `original/` folder.

### Where the repositories went

| Old repository | New location |
|---|---|
| Hand-Tracker | `projects/hand_tracking/` (`track_hands.py`, `finger_counter.py`, `volume_control.py`) |
| LeftHand_RightHand_Detector | `projects/hand_tracking/track_hands.py` (left/right banner) |
| LED_Control_Arduino_with_Python | `projects/gesture_led_control/led_control.py` |
| FacialLandmarks | `projects/facial_landmarks/face_mesh.py` |
| Face_Morphing | `projects/face_morphing/` (`morph.py`, `morph_affine.py`); images in `data/faces/` |
| blurface | `projects/face_privacy_filter/faceblur.py` |
| cascade_classifiers | `projects/cascade_classifiers/run_cascades.py`; LBP files in `data/cascades/lbp/` |

The MediaPipe hand and face models now run through `cv2.dnn` (`cv_landmarks.py`), so the
`mediapipe` package is no longer needed. Its legacy `mp.solutions` API, which all the old hand and
face scripts used, is deprecated and not available for every Python version.

### Bugs fixed in the merged code

**Hand-Tracker / LeftHand_RightHand_Detector**
- No check for a failed camera read: `cv2.cvtColor(None)` crashed when the camera disconnected.
- FPS as `1 / (cTime - pTime)` divided by zero when two frames had the same timestamp.
- `mp.solutions.hands.Hands(mode, maxHands, ...)` with positional arguments breaks on newer
  mediapipe versions, which added a `model_complexity` parameter in second place.
- FingerCountingProject.py: Windows `folderPath`; `os.listdir` order is arbitrary, so the pictures
  could be shown for the wrong count; 0 fingers showed `overlayList[-1]` by accident; the thumb test
  assumed a right hand; comparing tip and joint y values fails as soon as the hand tilts.
- VolumeHandControl.py: Windows-only (pycaw imported unconditionally); the volume was set in
  decibels, so most of the bar did almost nothing; the pinch distance depended on how far the hand
  was from the camera.

**LED_Control_Arduino_with_Python**
- ArduinoConnection.py opened `COM3` at import time, so the script crashed on any machine without
  that board, and `ledLight(val)` was defined without `self`.
- `pyfirmata` fails to import on Python 3.11+ (`inspect.getargspec` was removed); `pyfirmata2` is used.
- The LEDs followed every flicker of the finger count; changes are now debounced.
- HandTrackingModule.py was a duplicate of the Hand-Tracker one and was removed.

**FacialLandmarks**
- `cap.set` to 1100x1200, which most webcams reject; no exit key; an unused per-landmark loop.

**Face_Morphing**
- Hard-coded `C:\Users\...` paths and hand-typed point coordinates.
- The second image was warped into the first image's size without being resized.
- Blend weights `1 - i/300` and `(i + 1)/300` add up to more than 1.
- Three points and one global affine transform are not a morph; `morph.py` now uses 468 landmarks
  and a Delaunay triangulation, `morph_affine.py` keeps the fixed three-point version for comparison.

**blurface**
- Cascade path `'E:\PythonCodes\...'` with invalid escape sequences; `faces == ()` fails once a
  face is found; detection on the colour frame; a fixed 91x91 kernel; no check for a failed read.

**cascade_classifiers**
- No code. The 17 Haar files were byte-identical to those in opencv-python and are loaded from
  `cv2.data.haarcascades`; the 13 CUDA cascades need a CUDA build; the HOG cascade has not been
  supported since OpenCV 3.0. The 5 LBP cascades were kept.

### Added
- `cv_landmarks.py`: palm detection, hand landmarks with tracking and handedness, face mesh, eye
  aspect ratio, mouth ratio, head pose, Delaunay helper.
- `cv_helpers.py`: `open_video(fallback=...)`, `is_live()`, `FPS`, `HANDS_VIDEO`, `FACE_VIDEO`.
- `data/hands/`, `data/faces/`, `data/cascades/lbp/`, `data/video/hands.mp4` (built by `data/make_hand_clip.py`).
- `face_privacy_filter/privacy.py` marks frames without a face, like the original faceblur.py.
- Tests for finger counts, handedness and the face mesh measurements.

## 2.0.0 - restructure

The repository was reorganised from 15 flat scripts into 18 numbered topic folders with theory
notes, 6 projects, sample data, shared helpers and an automated test suite. Every original script was
kept (renamed into its topic) and fixed.

### Where the original files went

| Original | New location |
|---|---|
| `reading_image.py` | `01_getting_started/01_reading_image.py` |
| `saveimage.py` | `01_getting_started/02_save_image.py` |
| `check_transparency.py` | `01_getting_started/03_check_transparency.py` |
| `color_2_channels.py` | `02_image_basics/02_split_merge_channels.py` |
| `color_2_gray.py` | `03_color_spaces/01_bgr_to_gray.py` |
| `color_2_rgb.py` | `03_color_spaces/02_bgr_to_rgb.py` |
| `color_2_hsv.py` | `03_color_spaces/03_bgr_to_hsv.py` |
| `color_2_lab.py` | `03_color_spaces/04_bgr_to_lab.py` |
| `color_2_ycbcr.py` | `03_color_spaces/05_bgr_to_ycrcb.py` |
| `change_width.py` | `04_geometric_transforms/01_change_width.py` |
| `change_height.py` | `04_geometric_transforms/02_change_height.py` |
| `downsampling.py` | `04_geometric_transforms/03_downsampling.py` |
| `upsampling.py` | `04_geometric_transforms/04_upsampling.py` |
| `rescaling.py` | `04_geometric_transforms/05_rescaling.py` |
| `edge.py` | `08_edges_and_gradients/01_canny_edge.py` |
| `avengers.png`, `groot.jpg`, `groot_resized.jpg`, `lenna.jpg`, `mjolnir.jpg`, `scrappers.jpg` | `data/originals/` |

### Bugs fixed in the original scripts

**All scripts**
- Hard-coded absolute Windows paths (`C:\Users\Global\Documents\ocv\Youtube Videos\...` and
  `...\ocv\Images\...`) meant no script ran on any other machine, and the two folders did not match
  each other. Images now live in `data/` and are loaded relative to the repository.
- `cv2.imread` returns `None` for a missing file and the scripts crashed later with
  `'NoneType' object has no attribute 'shape'`. Loading now fails immediately with the path in the message.
- Most scripts never called `cv2.destroyAllWindows()`, leaving windows hanging in some IDEs.

**Per script**
- `check_transparency.py`: `peacock.png` was not in the repository, and `img[850][600]` raises
  `IndexError` for images smaller than 851x601. Uses a PNG with alpha from `data/` and picks pixels
  relative to the image size; adds an alpha-compositing demo.
- `saveimage.py`: comment said "read image as grey scale" while the flag was `IMREAD_UNCHANGED`; wrote
  into a different folder than it read from, and `imwrite` returns `False` silently if that folder is
  missing. Writes to `outputs/`, prints the status, sets JPEG quality and compares with PNG.
- `color_2_gray.py`: `gray_img` (method 1) was computed but never shown; the window titled
  "Grayscale Image" showed method 2. Both are shown and their difference is measured.
- `color_2_hsv.py`, `color_2_lab.py`, `color_2_ycbcr.py`: `imshow` displays any 3-channel array as BGR,
  so the converted image appears in false colours; the channels are now shown separately.
- `color_2_ycbcr.py`: the file name says YCbCr but `COLOR_BGR2YCrCb` produces Y, Cr, Cb order; renamed
  and documented.
- `color_2_rgb.py`: an RGB array shown with `imshow` swaps red and blue; now also plotted with
  Matplotlib, where RGB is correct.
- `upsampling.py`, `change_width.py`, `change_height.py`: used `INTER_AREA` to *enlarge*, which gives
  blocky results; switched to `INTER_CUBIC` and kept a comparison.
- `rescaling.py`: `h` and `w` were computed and never used; `cv2. imshow` with a stray space and a
  trailing comma in `fx = 0.1, fy = 0.1,)`; a fixed `(780, 540)` size distorted the aspect ratio and
  `INTER_NEAREST` aliased the downscale. All three variants are now shown and explained.
- `edge.py`: `cv2.Canny(img, 100, 100)` used the same low and high threshold, which disables
  hysteresis, and ran on an unblurred colour image. Now Gaussian blur + `Canny(100, 200)` plus an
  automatic median-based threshold, with the original call kept for comparison.

### OpenCV 5 compatibility

All code runs on OpenCV 4.10, 4.13 and 5.1 (tested). Differences handled:
- `CascadeClassifier`, `HOGDescriptor` and the KCF/CSRT trackers come from `opencv-contrib-python` on 5.x.
- AKAZE/BRISK moved to `cv2.xfeatures2d`; `cv_helpers.create_feature()` finds them on either version.
- `cv2.dnn` on 5.x reads ONNX and TFLite only; the DNN examples use TFLite models.
- Hough functions and `projectPoints` can return arrays without the middle axis; results are reshaped.
- A 1-D array of up to four numbers passed to `cv2.add` is treated as a scalar on 5.x.

### Added

- Topics 01-18 with a README of theory notes each; 71 new lesson scripts (86 in total).
- Projects: document scanner, motion surveillance, panorama stitcher, face privacy filter,
  AR marker overlay, people counter.
- `cv_helpers.py` (headless mode, safe loading, webcam -> sample video fallback, labelled grids) and
  `cv_models.py` (BlazeFace, EfficientDet-Lite0, EfficientNet-Lite0 pre/post-processing).
- `data/` with OpenCV sample images and video, `tests/test_scripts.py` running every script, CI workflow, ruff config.
