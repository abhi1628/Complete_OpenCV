# Face privacy filter

Finds every face in photos or video and blurs or pixelates it before sharing.

![privacy](../../docs/images/face_privacy.jpg)

```bash
python privacy.py                                  # demo: poster (pixelate) + animated clip (blur)
python privacy.py team_photo.jpg --effect pixelate
python privacy.py --video 0                        # webcam
python privacy.py --video clip.mp4 --detector dnn --effect solid
```

Outputs in `outputs/privacy/`. Frames without a face are marked "No face found".

`faceblur.py` is the short version from the old **blurface** repository: one Haar cascade, a
Gaussian blur on each face, about 60 lines. It is a good first read before `privacy.py`.

```bash
python faceblur.py                                 # webcam, else data/video/megamind.mp4
```

## How it works

- **Two detectors, merged.** BlazeFace (a 230 KB DNN run through `cv2.dnn`) handles pose, lighting
  and partial occlusion well but is trained for faces near the camera. The Haar cascade finds many
  small frontal faces. In `auto` mode both run and overlapping boxes are merged with non-maximum
  suppression: 14 faces on the sample poster, faces in 118 of 120 frames of the sample clip.
- **Soft-edged effect.** The blur, pixelation or flat colour is applied in an ellipse 15 % larger than
  the face box with a feathered mask, which looks natural and covers hair line and chin. The blur
  kernel grows with the face, so large faces are hidden, not just softened.
- **Temporal smoothing for video.** Each face box is remembered for 5 frames after its last
  detection (matched by IoU), so a single missed detection never reveals a face for a frame.

## Limitations

A privacy tool should fail closed. Profile faces far from the camera can be missed by both detectors;
for production use a full-range detector (e.g. YuNet or SCRFD exported to ONNX), lower thresholds and
manual review of the output.

## Fixes to the original faceblur.py

`original/faceblur.py` loaded the cascade from `'E:\PythonCodes\...'` (one machine only, and the
backslashes are invalid escape sequences), compared the result with `faces == ()` (which fails once a
face is found, because the result is then a NumPy array), ran the cascade on the colour frame instead
of an equalised grey one, used a fixed 91x91 kernel that leaves small faces recognisable, and
crashed when the camera returned no frame.
