# models

| File | Size | Task | Source | Licence |
|---|---|---|---|---|
| `blaze_face_short_range.tflite` | 0.2 MB | face detection + 6 landmarks | MediaPipe | Apache-2.0 |
| `efficientdet_lite0.tflite` | 14 MB | object detection, 80 COCO classes | MediaPipe | Apache-2.0 |
| `efficientnet_lite0.tflite` | 18 MB | image classification, 1000 ImageNet classes | MediaPipe | Apache-2.0 |

Only BlazeFace is committed. The two larger models are downloaded from
`storage.googleapis.com/mediapipe-models/` the first time a script needs them (or run
`python models/download_models.py`). They are listed in `.gitignore`.

All three are TFLite files, which `cv2.dnn.readNet()` loads directly on OpenCV 4.8+ and 5.x.
OpenCV 5 dropped the Caffe, Darknet and TensorFlow `.pb` importers; ONNX and TFLite are the
supported formats now. Pre- and post-processing for each model is in `cv_models.py`.
