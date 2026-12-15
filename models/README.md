# models

| File | Size | Task | Source | Licence |
|---|---|---|---|---|
| `blaze_face_short_range.tflite` | 0.2 MB | face detection + 6 landmarks | MediaPipe | Apache-2.0 |
| `efficientdet_lite0.tflite` | 14 MB | object detection, 80 COCO classes | MediaPipe | Apache-2.0 |
| `efficientnet_lite0.tflite` | 18 MB | image classification, 1000 ImageNet classes | MediaPipe | Apache-2.0 |
| `hand_landmarker.task` | 7.8 MB | palm detection + 21 hand landmarks, handedness | MediaPipe | Apache-2.0 |
| `emotion_cnn.onnx` | 1.3 MB | 7 facial expressions from a 48x48 grey face | trained on FER2013 in projects/emotion_detection, converted from Keras | MIT (this repository) |
| `face_landmarker.task` | 3.8 MB | 478 face landmarks (the BlendShapes model inside is not used) | MediaPipe | Apache-2.0 |

Only BlazeFace and the emotion model are committed. The others are downloaded from
`storage.googleapis.com/mediapipe-models/` the first time a script needs them (or run
`python models/download_models.py`). They are listed in `.gitignore`.

A `.task` file is a zip of TFLite models. `cv_models.ensure_task_member()` extracts the ones the
scripts need into `hand_landmarker/` and `face_landmarker/` next to it (also gitignored).

All of them are TFLite files, which `cv2.dnn.readNet()` loads directly on OpenCV 4.8+ and 5.x.
OpenCV 5 dropped the Caffe, Darknet and TensorFlow `.pb` importers; ONNX and TFLite are the
supported formats now. Pre- and post-processing for each model is in `cv_models.py`.
