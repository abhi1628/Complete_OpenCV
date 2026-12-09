# AR marker overlay

Estimates the camera pose from an ArUco marker board in every frame and renders 3-D content on it:
coordinate axes, a cube standing on the board and a picture mapped onto the board plane.

![ar](../../docs/images/ar_overlay.jpg)

```bash
python ar_overlay.py                     # synthetic camera orbit, reports pose error
python ar_overlay.py --print-board       # board.png to print (14 cm wide)
python ar_overlay.py --source 0 --fx 900 # live webcam with an approximate focal length
```

## How it works

1. **Board**: a 3x2 `GridBoard` of 4 cm markers from the 5x5-bit dictionary. The board texture is
   drawn by the script so the pixel-to-metre mapping is exact.
2. **Test video with ground truth**: a virtual camera orbits the board. Each frame is rendered with the
   plane homography `H = K [r1 r2 t] S` (S converts texture pixels to metres), plus blur and noise.
   Because the true pose is known, the estimate can be scored.
3. **Detection**: `ArucoDetector.detectMarkers` finds marker corners and IDs; `board.matchImagePoints`
   pairs them with their 3-D positions (up to 24 correspondences).
4. **Pose**: `solvePnP` with the `SOLVEPNP_IPPE` solver, designed for planar targets.
5. **Rendering**: `projectPoints` places the cube and the picture's corners; `drawFrameAxes` draws axes.

## Accuracy on the synthetic orbit (150 frames)

Pose found in 150/150 frames. Rotation error median 0.40 deg (max 0.96), translation error median
1.5 mm (max 3.1) at about 26 cm from the board.

## Live use

Calibrate the camera first (`16_camera_calibration_and_3d/01_calibrate_camera.py`) and pass the real
`K` and distortion; `--fx` is only a rough guess. Print the board flat, matte paper avoids glare.
