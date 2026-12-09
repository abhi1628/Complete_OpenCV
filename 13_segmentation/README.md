# 13 Segmentation

## Theory

Segmentation splits an image into meaningful regions. Thresholding (topic 05) is the simplest form;
these methods handle harder cases.

### K-means colour clustering

`cv2.kmeans(data, K, None, criteria, attempts, KMEANS_PP_CENTERS)` groups pixel colours into K clusters
by alternately assigning each sample to its nearest centre and moving each centre to the mean of its
samples, minimising the *compactness* `sum ||x - c(x)||^2`. Replacing each pixel by its centre gives
colour quantisation; the centres are the image's dominant palette. k-means++ seeding and several
`attempts` avoid poor local minima.

### Watershed

Treat the gray image (or a distance map) as a landscape and flood it from **markers**; where floods
from different markers meet, a dam (boundary, label -1) is built. Without markers it over-segments, so
the usual recipe for touching objects is:

1. threshold + opening -> foreground mask
2. dilate -> *sure background*
3. `distanceTransform` (distance to the nearest background pixel) -> its **local maxima** are object
   centres -> *sure foreground*
4. the band in between is *unknown* (marker 0)
5. `connectedComponents` on the sure foreground gives one marker per object; `cv2.watershed` fills the rest.

### GrabCut

Models foreground and background colours with Gaussian Mixture Models and finds the labelling that
minimises a graph-cut energy (colour fit + smoothness across neighbouring pixels), iterating both
steps. Initialise with a rectangle around the object (`GC_INIT_WITH_RECT`) and optionally refine with
user strokes (`GC_INIT_WITH_MASK`). Mask values: 0 background, 1 foreground, 2 probable background,
3 probable foreground.

### Flood fill

`cv2.floodFill` grows a region from a seed point to all connected pixels whose colour is within
`loDiff`/`upDiff` - the "magic wand". With `FLOODFILL_FIXED_RANGE` the comparison is against the seed,
otherwise against each neighbour. Flooding the background of a binary image and inverting it fills holes.

## Scripts

| Script | What it shows |
|---|---|
| `01_kmeans_color_quantization.py` | K = 2, 4, 8, 16 and the dominant-colour palette |
| `02_watershed.py` | separating 8 touching coins that thresholding merges into 3 blobs |
| `03_grabcut.py` | cut a player out of a photo from a rectangle |
| `04_flood_fill_and_contours_mask.py` | magic wand and hole filling |
