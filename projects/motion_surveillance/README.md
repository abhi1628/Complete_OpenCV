# Motion surveillance

Watches a camera or video, logs motion **events**, saves a snapshot of each and builds an activity heatmap.

![heatmap](../../docs/images/surveillance_heatmap.jpg)

```bash
python surveillance.py                              # webcam, or data/video/vtest.mp4 without one
python surveillance.py --source cctv.mp4 --min-area 800 --cooldown 25
```

Outputs in `outputs/surveillance/`: `annotated.mp4`, `events.csv`, `heatmap.png`, `snapshots/event_XX.jpg`.

## How it works

- **Background model.** MOG2 learns every pixel's normal colours over `history` frames. The first
  `--warmup` frames only train the model (shown as LEARNING) so the start of the video does not
  count as motion.
- **Mask cleanup.** Shadow pixels (value 127) are discarded, opening removes speckle, closing joins a
  person's parts into one blob, blobs under `--min-area` pixels are ignored.
- **Events with hysteresis.** An event opens after `--start` consecutive frames with motion and closes
  after `--cooldown` still frames, so a person pausing briefly does not split one event into many.
  The snapshot is the frame with the largest moving area in the event.
- **Heatmap.** The foreground masks are accumulated over time; the square root compresses the range
  so occasional paths stay visible next to busy ones.

## Tuning

| Symptom | Change |
|---|---|
| leaves, rain or noise trigger events | raise `--min-area`, raise MOG2 `var_threshold` |
| one visit splits into many events | raise `--cooldown` |
| people standing still vanish | increase `history` (slower background update) |
| lights switching on trigger events | add a check on the fraction of the frame that changed and reset the model |

On the sample clip people are visible almost continuously, so it produces one long event; on typical
CCTV footage with gaps you get one row per visit.
