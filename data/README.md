# data

| Path | What | Source |
|---|---|---|
| `originals/` | images from the first version of this repository | repository author |
| `*.jpg`, `*.png` (top level) | standard test images: fruits, baboon, building, sudoku, smarties, messi5, box/box_in_scene, graf1/3, apple/orange, aloeL/R, rubberwhale1/2, digits, cards, notes, ... | OpenCV `samples/data` (BSD/Apache-2.0) |
| `calibration/left*.jpg` | 13 chessboard views (9x6 inner corners) | OpenCV `samples/data` |
| `stitching/boat1-3.jpg` | overlapping river photos, resized to 900x600 | `opencv_extra/testdata/stitching` |
| `video/vtest.mp4` | pedestrians, 768x576, 10 fps, 795 frames (re-encoded from `vtest.avi`) | OpenCV `samples/data` |
| `video/megamind.mp4` | animated clip with large faces, 720x528 (re-encoded from `Megamind.avi`) | OpenCV `samples/data` |
| `hands/*.jpg` | fist, pointing_up, victory, thumb_up, left_hands, right_hands | MediaPipe test assets (Apache-2.0) |
| `hands/finger_icons/1-6.jpg` | finger-count pictures (6 = fist, shown for 0) | Hand-Tracker repository (repository author) |
| `video/hands.mp4` | 12 s, 640x480, built from the six hand photos with zoom and drift | `make_hand_clip.py` |
| `faces/*.jpg` | portraits for face morphing and the face mesh | Face_Morphing repository (repository author) |
| `cascades/lbp/*.xml` | five LBP cascades (frontal face, improved, profile, cat face, silverware) | OpenCV `data/lbpcascades` (BSD/Apache-2.0), via cascade_classifiers |
| `emotions/test_1-4.jpg` | test photos for emotion detection, resized to at most 640 px | Emotion_Detection repository (repository author) |
| `licenseplate_motion.jpg` | car with a number plate, for the plate cascade | OpenCV `samples/data` |
| `document_photo.jpg` | rendered photo of a page for the document scanner | `projects/document_scanner/make_sample.py` |

`graf*.jpg` were downscaled to 60 % and the videos re-encoded as H.264 to keep the repository small.
