# Emotion detection

Finds faces and labels each with one of seven expressions: angry, disgust, fear, happy, sad,
surprise, neutral. Rebuilt from the **Emotion_Detection** repository.

![emotion detection](../../docs/images/emotion.jpg)

```bash
python emotion.py                          # webcam, else data/video/megamind.mp4
python emotion.py --image                  # the four test photos in data/emotions/
python emotion.py --image me.jpg --detector haar
```

Outputs in `outputs/emotion/` (`emotions.png` for photos, `emotion.mp4` for video).

## How it works

1. **Find the face.** BlazeFace (default) or the Haar cascade the original used.
2. **Crop like the training data.** FER2013 images are 48x48 grey crops of the face alone, so the
   face box is cut out as a square, converted to grey and resized to 48x48. The original notebooks
   tested on whole photos shrunk to 48x48, which is why the shouting man in `test_3.jpg` came out
   as "Fear" there and comes out as "Angry" here.
3. **Classify.** A small CNN (5 convolution layers, 339 k parameters) gives a probability for each
   of the 7 classes. In video the probabilities are averaged with the previous frame's for the same
   face, so the label does not flicker.

The network was trained with the notebooks in `original/` on FER2013 (28,709 training faces). The
notebook runs report **53-57 % accuracy** on the FER2013 private test set. For comparison, people
agree with the FER2013 labels about 65 % of the time and the best published models reach about 75 %.
Expect happy, surprise and neutral to be reliable, and fear, sad and disgust (only 547 training
images) much less so. Expressions are not the same thing as emotions: a model like this reads
faces, not feelings.

## The model file

`models/emotion_cnn.onnx` (1.3 MB) is the trained Keras model `face_model.h5` converted to ONNX:

```bash
pip install h5py onnx
python convert_model.py face_model.h5      # writes ../../models/emotion_cnn.onnx
```

`convert_model.py` reads the layers and weights from the HDF5 file directly, folds each
BatchNormalization into the layer before it and writes an ONNX graph. Its output matches Keras to
within 3e-7 and loads in `cv2.dnn` on OpenCV 4.10, 4.13 and 5.1, so the project does not need
TensorFlow. If you retrain with the notebooks, convert the new `face_model.h5` the same way.

## Files

| File | What it is |
|---|---|
| `emotion.py` | detection on photos, webcam or video |
| `convert_model.py` | Keras `.h5` to ONNX converter (needs `h5py` and `onnx`) |
| `original/` | the old webcam script and the three Colab training notebooks, unchanged |

## Fixes to the original

- `Emotion_Detection_Webcam.py` loaded the model from `E:\PythonCodes\...`, needed TensorFlow
  for inference, did not check for a failed camera read, and ran `model.predict` (slow, with a
  progress bar) for every face in every frame.
- The old README listed the classes in the wrong order (Neutral fourth) and its example divided the
  pixels by 255; the model was trained on the FER2013 order with Neutral last and on raw 0-255 values,
  so that example gave wrong labels.
- The notebooks label the last class "Natural" instead of "Neutral".

`data/emotions/test_1-4.jpg` are the test photos from the original repository, resized to at most
640 pixels.
