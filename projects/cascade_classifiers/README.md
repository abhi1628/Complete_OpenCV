# Cascade classifiers

Runs the useful Haar and LBP cascades on sample images and compares the two kinds. This replaces
the **cascade_classifiers** repository, which was 36 XML files without code.

![cascades](../../docs/images/cascades.jpg)

```bash
python run_cascades.py
python run_cascades.py --cascade lbpcascade_frontalface_improved.xml --image photo.jpg
```

```
cascade                                  image                      found      ms
haarcascade_frontalface_default.xml      avengers.png                  18   541.4
lbpcascade_frontalface.xml               avengers.png                  10   161.1
haarcascade_frontalface_alt2.xml         lenna.jpg                      1    12.0
haarcascade_russian_plate_number.xml     licenseplate_motion.jpg        1    35.2
haarcascade_fullbody.xml                 vtest                          3    39.3
face -> eyes, smile (ledger.jpg)                                    face 1, eye 2, smile 1
```

The theory (Haar features, integral images, AdaBoost, the cascade) is in
[15_object_detection](../../15_object_detection/README.md). This project is about using them well:

- **Haar vs LBP.** LBP cascades compare pixel intensities instead of summing rectangles, so they use
  integers only and are 3-4x faster, at the cost of more misses. Fine for a Raspberry Pi, worse for a
  group photo.
- **Search inside a face.** Eyes and smiles are small, simple patterns. On a whole image the smile
  cascade fires on dozens of places; inside the bottom third of a face box it finds the one smile.
- **Parameters.** `scaleFactor` (1.05-1.3) trades speed for missing in-between sizes;
  `minNeighbors` (3-25) trades false positives for misses; `minSize` drops tiny boxes early.
- Always run them on an equalised grey image (`cv2.equalizeHist`); that is what they were trained on.

## What happened to the 36 files

| In the old repo | Now |
|---|---|
| `haarcascades/*.xml` (17 files) | byte-identical to the files in opencv-python; loaded from `cv2.data.haarcascades` |
| `haarcascades_cuda/*.xml` (13 files) | dropped: only usable with a CUDA build of OpenCV (`cv2.cuda_CascadeClassifier`) |
| `hogcascades/hogcascade_pedestrians.xml` | dropped: HOG cascades are not supported since OpenCV 3.0; use `cv2.HOGDescriptor` (see 15_object_detection) |
| `lbpcascades/*.xml` (5 files) | kept in `data/cascades/lbp/` |

Cascades are 2001 technology. For faces, BlazeFace (used in face_privacy_filter and facial_landmarks)
is more accurate on turned and badly lit faces and just as fast. On OpenCV 5, `CascadeClassifier` is
in the contrib package (`opencv-contrib-python`).
