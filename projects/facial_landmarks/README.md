# Facial landmarks

478 face-mesh points per face, plus three measurements built on them: blinks, mouth opening and head
pose. Rebuilt from the **FacialLandmarks** repository.

![face mesh](../../docs/images/face_mesh.jpg)

```bash
python face_mesh.py                         # webcam, else data/video/megamind.mp4
python face_mesh.py --image                 # the sample portraits in data/faces/
python face_mesh.py --image me.jpg --style points
```

Outputs in `outputs/face_mesh/`. The face landmark model (3.8 MB) downloads on first run.

## How it works

1. **Face detection.** BlazeFace (bundled, 230 KB) gives a box and six keypoints per face.
2. **Alignment.** The crop is rotated so the eyes are level and enlarged 1.5x, then resized to 256x256.
3. **Landmarks.** MediaPipe's face landmark model, run in `cv2.dnn`, returns 478 points: 468 for the
   face surface and 10 for the irises. The mesh is drawn as a Delaunay triangulation of the points.

**Eye aspect ratio** (Soukupova and Cech, 2016) compares the eye's height with its width:

    EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|)

It is about 0.25-0.35 for an open eye and falls below 0.2 when the eye closes. A blink is counted
when EAR drops under the threshold and comes back up.

**Mouth ratio** is the inner-lip gap divided by the mouth width; above about 0.3 the mouth is open.

**Head pose.** Six landmarks (nose tip, chin, eye corners, mouth corners) are matched to the same
points on a generic 3-D face. `cv2.solvePnP` finds the rotation and translation that project the
3-D points onto the image, and the rotation is split into yaw (left/right), pitch (up/down) and
roll (tilt). The camera is approximated with focal length = image width, which is good to a few
degrees. The red, green and blue arrows are the face's x, y and z axes.

`original/FacialLandmarkDetection.py` is the old script. It set the camera to 1100x1200 (most
webcams reject that), had no way to quit and computed every pixel position without using it.
