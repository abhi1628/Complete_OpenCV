# Hand tracking

21 landmarks per hand, left/right labels, a finger counter and pinch volume control.
Merges the old **Hand-Tracker** and **LeftHand_RightHand_Detector** repositories.

![hand tracking](../../docs/images/hand_tracking.jpg)

```bash
python track_hands.py                       # landmarks, left/right banner, FPS
python track_hands.py --image ../../data/hands/left_hands.jpg
python finger_counter.py                    # 0-5 per hand, with the matching picture
python finger_counter.py --image ../../data/hands/victory.jpg
python volume_control.py                    # thumb-index pinch sets the volume
```

Each script uses the webcam (mirrored like a selfie) and falls back to `data/video/hands.mp4`
when there is none. Outputs go to `outputs/<script>/`. The hand models (7.8 MB) are downloaded
on first run from Google's MediaPipe model storage; see [models/README.md](../../models/README.md).

## How it works

The original code used the `mediapipe` package. These scripts run the same two MediaPipe models
directly in `cv2.dnn`, so the only dependency is OpenCV (4.8+ or 5.x). The pipeline lives in
[`cv_landmarks.py`](../../cv_landmarks.py):

1. **Palm detector** (192x192 input). An SSD-style network scores 2016 anchors; each hit gives a
   palm box and 7 keypoints. Overlapping boxes are merged with non-maximum suppression.
2. **Hand region.** The wrist and middle-finger base set the rotation, so the hand is always cropped
   upright, and the box is enlarged 2.6x to hold the whole hand.
3. **Landmark model** (224x224 crop). It returns 21 (x, y, z) points, a hand-presence score and the
   probability that it is a right hand. The points are mapped back through the inverse rotation.
4. **Tracking.** In video the next frame's crop comes from the previous landmarks, so the palm
   detector only runs when a hand is lost or a new one could appear. This is what makes it fast
   (around 30-50 FPS on a laptop CPU).

**Counting fingers.** A finger is up when its tip is further from the wrist than its middle joint
(by 10 %). This works with the hand tilted or upside down, unlike comparing y coordinates. The thumb
is up when its tip is far from the index base and further from the little-finger base than the
joint below it. The count shown is the most common one in the last 5 frames.

**Volume.** The thumb-index distance divided by the palm length (wrist to middle-finger base) is
mapped linearly to 0-100 %, smoothed and snapped to 5 % steps. On Windows, `pip install pycaw`
makes it change the system volume; elsewhere the level is only drawn.

## Files

| File | From | What changed |
|---|---|---|
| `track_hands.py` | HandTrackingMin.py, HandTrackGame.py, HandTrackingModule.py, LHRHD.py | one script; cv2.dnn models; tracking |
| `finger_counter.py` | FingerCountingProject.py | tilt-proof finger test, both hands, smoothing, fist picture for 0 |
| `volume_control.py` | VolumeHandControl.py | runs on any OS, scale-independent pinch, linear volume |
| `original/` | all of the above | the code as it was, for reference (needs `pip install mediapipe` and a webcam) |

The finger pictures are in `data/hands/finger_icons/`; the test photos in `data/hands/` come from
the MediaPipe test assets (Apache 2.0).
