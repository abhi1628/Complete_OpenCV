# 03 Colour spaces

## Theory

A colour space is a coordinate system for colour. The same pixel can be described in several, and
each makes different tasks easy.

| Space | Channels (8-bit range in OpenCV) | Good for |
|---|---|---|
| BGR | B, G, R (0-255) | storage and display; poor for colour logic because all three mix light and colour |
| Gray | Y = 0.299 R + 0.587 G + 0.114 B | edges, features, anything that ignores colour |
| HSV | H 0-179 (degrees / 2), S 0-255, V 0-255 | picking objects by colour; hue barely changes with lighting |
| HLS | H, L, S | like HSV with lightness instead of value |
| L\*a\*b\* | L 0-255, a and b offset by 128 | perceptual distances, colour correction, CLAHE on L |
| YCrCb | Y (luma), Cr, Cb | JPEG and video compression, skin detection |
| Luv | L, u, v | perceptually uniform alternative to Lab |

**Why gray is not the plain average.** The eye is most sensitive to green and least to blue, so the
luminance weights above (ITU-R BT.601) give a gray image whose brightness matches what we perceive.

**Hue wraps around.** Red sits at both ends of the hue circle (0 and 179), so selecting red needs two
`inRange` calls joined with OR. Low-saturation pixels (gray, white, black) have unreliable hue; set a
minimum S and V in the range.

**Displaying non-BGR images.** `imshow` interprets any 3-channel array as BGR. An HSV or Lab image
shown directly looks psychedelic; that is not the "real" look of the space. Show the channels one at
a time instead, as these scripts do.

**Lossy round trips.** Converting 8-bit BGR to HSV and back is not perfectly reversible because of
rounding (hue has only 180 levels). Convert once, work, convert back once.

## Scripts

| Script | What it shows | Original |
|---|---|---|
| `01_bgr_to_gray.py` | `cvtColor` vs `imread(..., 0)` vs channel mean | `color_2_gray.py` |
| `02_bgr_to_rgb.py` | why Matplotlib needs RGB | `color_2_rgb.py` |
| `03_bgr_to_hsv.py` | H, S, V channels | `color_2_hsv.py` |
| `04_bgr_to_lab.py` | L, a, b channels | `color_2_lab.py` |
| `05_bgr_to_ycrcb.py` | Y, Cr, Cb channels | `color_2_ycbcr.py` |
| `06_color_segmentation_hsv.py` | `inRange` masks, counting sweets per colour | new |
| `07_color_space_comparison.py` | every channel of six spaces in one grid | new |

## Exercise

Point your webcam at a coloured object and adapt `06_color_segmentation_hsv.py` to track it: read
frames with `cv_helpers.open_video()`, threshold in HSV, take the largest contour, draw its centre.
