# Changes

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
