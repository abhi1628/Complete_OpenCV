# People counter

Detects pedestrians, tracks them across frames and counts how many cross a line in each direction.

![counter](../../docs/images/people_counter.jpg)

```bash
python people_counter.py                                  # data/video/vtest.mp4, DNN detector
python people_counter.py --detector hog                   # classical HOG + SVM, no download
python people_counter.py --source 0 --orientation horizontal --line 0.6
```

Outputs in `outputs/people_counter/`: `counted.mp4`, `tracks.csv`.

## How it works

- **Detection**: EfficientDet-Lite0 through `cv2.dnn` keeps the `person` class (about 40 ms per frame
  on a laptop CPU). If the model cannot be downloaded, the script falls back to the HOG people detector.
- **Tracking**: a centroid tracker matches each detection to the nearest existing track, closest pairs
  first, within a distance gate of 8 % of the frame size. Unmatched detections start new tracks;
  tracks unmatched for 8 frames end. This tolerates a few missed detections.
- **Counting**: each track is counted once, when its centroid has moved from one side of the line to
  the other relative to where the track started. The direction gives "in" or "out".

## Results on the sample video (795 frames)

54 tracks of 5+ frames; 7 crossings to the right and 11 back with the DNN detector. The HOG detector
finds fewer people (smaller, partly occluded pedestrians are missed), so it counts fewer crossings.

## Limitations and next steps

- When two people cross paths the greedy matcher can swap their IDs; a Kalman filter for motion
  prediction plus Hungarian assignment (SORT), or appearance features (DeepSORT), fixes most swaps.
- Counts depend on the detector's recall at the line; place the line where people are large and unoccluded.
