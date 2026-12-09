# 01 Getting started: images and video in and out

## Theory

**A digital image is a 2-D grid of samples.** In OpenCV-Python it is a NumPy `ndarray`:

| Image | `shape` | `dtype` |
|---|---|---|
| grayscale | `(rows, cols)` | `uint8` (0-255) |
| colour | `(rows, cols, 3)` in **B, G, R** order | `uint8` |
| colour + transparency | `(rows, cols, 4)` = B, G, R, A | `uint8` |
| results of maths (gradients, DFT) | any | `float32` / `float64` |

Rows come first, so a pixel is `img[y, x]`, while most OpenCV functions that take a size or a
point use `(x, y)` / `(width, height)`. Mixing the two orders is the most common beginner bug.

**BGR, not RGB.** OpenCV keeps the channel order of the early camera drivers it was written for.
Matplotlib, PIL and deep learning frameworks expect RGB, so convert with
`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before handing images to them.

**Reading never raises.** `cv2.imread` returns `None` when the path is wrong or the format is
unsupported; the failure only shows up later as `'NoneType' object has no attribute 'shape'`.
Always check the result (`cv_helpers.load()` does this for you). The read flag decides what you get:
`IMREAD_COLOR` (always 3 channels), `IMREAD_GRAYSCALE`, `IMREAD_UNCHANGED` (keeps alpha and 16-bit depth).

**Writing picks the codec from the extension.** JPEG is lossy (`IMWRITE_JPEG_QUALITY` 0-100), PNG is
lossless (`IMWRITE_PNG_COMPRESSION` 0-9 trades speed for size). `imwrite` returns `False` instead of
raising, for example when the folder does not exist.

**Windows need an event loop.** `cv2.imshow` only draws when `cv2.waitKey` runs. `waitKey(0)` waits
for a key forever; `waitKey(1)` gives the GUI one millisecond, which is what video loops use.
`waitKey` returns the key code, so `if cv2.waitKey(1) & 0xFF == ord("q")` quits on `q`.

**Video is a sequence of images.** `cv2.VideoCapture(0)` opens the first camera, `VideoCapture("file.mp4")`
a file or stream. `read()` returns `(ok, frame)`; `ok` is `False` at the end of the file. A
`VideoWriter` needs a FourCC codec code (`mp4v`, `XVID`, `MJPG`), the fps and the exact frame size
`(width, height)`; frames of a different size are silently dropped.

## Scripts

| Script | What it shows |
|---|---|
| `01_reading_image.py` | versions, `imread`, shape/dtype, showing a window (original: `reading_image.py`) |
| `02_save_image.py` | resize then `imwrite` as JPEG and PNG, compare file sizes (original: `saveimage.py`) |
| `03_check_transparency.py` | 4-channel PNG, reading the alpha channel, alpha compositing (original: `check_transparency.py`) |
| `04_image_properties.py` | an image is a NumPy array: views vs copies, BGR vs RGB |
| `05_video_io.py` | webcam or file in, processed video out; falls back to `data/video/vtest.mp4` |

## Functions

`cv2.imread`, `cv2.imwrite`, `cv2.imshow`, `cv2.waitKey`, `cv2.destroyAllWindows`,
`cv2.VideoCapture`, `cv2.VideoWriter`, `cv2.VideoWriter_fourcc`, `cap.get(cv2.CAP_PROP_FPS)`

## Pitfalls

- Windows paths in string literals: `"C:\new"` contains a newline. Use `pathlib.Path` or raw strings.
- `cv2.imread` cannot open paths with non-ASCII characters on Windows; use
  `cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)`.
- Slicing (`img[0:50, 0:50]`) returns a view. Edit a `.copy()` if the original must stay intact.
