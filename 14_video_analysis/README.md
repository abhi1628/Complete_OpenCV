# 14 Video analysis: motion, background subtraction, optical flow, tracking

Every script here opens the webcam when a display is available and falls back to
`data/video/vtest.mp4` (or takes a file path / camera index as the first argument). Press `q` to stop.
`CV_MAX_FRAMES=100` limits the number of frames processed.

## Theory

### Detecting motion

- **Frame differencing**: `|frame_t - frame_{t-1}|` thresholded. Simple, but only edges of moving
  objects light up and it reacts to camera noise and lighting flicker.
- **Background subtraction** learns what the empty scene looks like and flags pixels that do not fit.
  **MOG2** models every pixel as a mixture of Gaussians (adapting the number of components); **KNN**
  keeps recent samples and checks how many are near the current value. Both can mark shadows (value 127)
  so you can drop them. `history` controls how fast objects that stop moving melt into the background.

### Optical flow

Optical flow estimates the apparent motion `(u, v)` of each pixel between frames, assuming brightness
constancy: `I(x, y, t) = I(x + u, y + v, t + 1)`, which linearises to `Ix u + Iy v + It = 0` - one
equation, two unknowns (the *aperture problem*).

- **Lucas-Kanade** (sparse) assumes the flow is constant in a small window and solves the resulting
  least-squares system for selected corners (good features to track: both eigenvalues large). The
  pyramidal version handles larger motions coarse-to-fine.
- **Farneback** (dense) approximates each neighbourhood by a quadratic polynomial and estimates the
  displacement of the polynomial for every pixel. Visualise with hue = direction, brightness = speed.

### Tracking

- **MeanShift** moves a window up the gradient of a probability image (histogram back projection)
  until it sits on the densest region. Window size is fixed.
- **CamShift** reruns MeanShift and re-estimates the window's size and orientation from image
  moments, so it follows objects that approach or rotate. Both rely on colour: they fail on gray,
  low-saturation targets.
- **Tracker API** (`TrackerMIL`, `TrackerKCF`, `TrackerCSRT`): learn an appearance model online from
  the first box. KCF is fastest but loses small targets and scale changes; CSRT is the most accurate
  of the three at ~20 ms/frame; MIL is robust but slow. KCF and CSRT need `opencv-contrib-python`.

## Scripts

| Script | What it shows |
|---|---|
| `01_frame_differencing.py` | motion boxes from consecutive frame differences |
| `02_background_subtraction.py` | MOG2 vs KNN masks, shadows, learned background |
| `03_optical_flow_lucas_kanade.py` | tracks of corners over time |
| `04_dense_optical_flow.py` | Farneback flow field, arrows, warp check (error drops from 5.8 to 1.8) |
| `05_meanshift_camshift.py` | CamShift resizes its window, MeanShift cannot |
| `06_object_trackers.py` | MIL vs KCF vs CSRT speed and failures |
