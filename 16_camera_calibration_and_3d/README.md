# 16 Camera calibration and 3-D vision

## Theory

### The pinhole camera

A 3-D point `X` in world coordinates projects to pixel `x` by
`s [u, v, 1]^T = K [R | t] X`:

- `R, t` (extrinsics): rotation and translation from the world to the camera frame.
- `K` (intrinsics) = `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`: focal lengths in pixels and the
  principal point.

Real lenses add **distortion**: radial (`k1, k2, k3`, straight lines bow outward = barrel, or inward =
pincushion) and tangential (`p1, p2`, lens not parallel to the sensor). OpenCV's vector is
`(k1, k2, p1, p2, k3)`.

### Calibration

Photograph a pattern with known geometry (a chessboard: corners at `(i, j, 0) * square_size`) from
10-20 viewpoints. `findChessboardCorners` + `cornerSubPix` find the corners; `calibrateCamera`
solves for `K`, the distortion coefficients and one `(R, t)` per image by minimising the
**reprojection error** (distance between detected corners and corners projected with the estimates).
RMS < 0.5 px is a good calibration. Vary the board's tilt and position across the whole frame.

### Using a calibration

- **Undistort**: `cv2.undistort`, or `initUndistortRectifyMap` once + `remap` per frame for video.
  `getOptimalNewCameraMatrix(alpha)` chooses between cropping (alpha 0) and keeping all pixels (1).
- **Pose estimation (PnP)**: given 3-D points of a known object and their 2-D detections,
  `cv2.solvePnP` returns the object's `rvec` (Rodrigues rotation vector) and `tvec`. `projectPoints`
  then draws any 3-D model onto the image - the basis of augmented reality.

### Stereo depth

Two cameras a **baseline** `B` apart see a point at horizontal positions differing by the
**disparity** `d`. After rectification (rows aligned), `depth Z = f * B / d`: near objects have large
disparity. `StereoBM` matches blocks along each row (fast, noisy); `StereoSGBM` adds smoothness
penalties `P1` (small disparity changes) and `P2` (large jumps) aggregated over several directions
(slower, much cleaner). Real metric depth needs `stereoCalibrate` + `stereoRectify` for `f` and `B`.

## Scripts

| Script | What it shows |
|---|---|
| `01_calibrate_camera.py` | calibration from 13 chessboard photos (RMS 0.41 px), per-image error, saves `camera.yml` |
| `02_undistort.py` | `undistort` vs `remap` and cropping to the valid region |
| `03_pose_estimation.py` | `solvePnP`, axes and a cube drawn on the board |
| `04_stereo_depth.py` | StereoBM vs StereoSGBM disparity maps |
| `calib_utils.py` | shared helpers (board points, corner finding, calibration) |

Calibrate your own camera: `python 01_calibrate_camera.py path/to/photos` with a printed 9x6
inner-corner chessboard.
