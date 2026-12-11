# Face morphing

Turns one face into another. Rebuilt from the **Face_Morphing** repository.

![morph](../../docs/images/face_morph.jpg)

```bash
python morph.py                       # data/faces/daniel.jpg -> ledger.jpg (landmark morph)
python morph.py a.jpg b.jpg --frames 60
python morph_affine.py                # the original three-point method, fixed
```

Outputs: `outputs/morph/morph.mp4` (A to B and back) and `morph_steps.png`.

## How it works

A morph is two things at once: the **shape** moves from face A to face B, and the **colours** fade
from A to B. Fading alone gives a double exposure; the shape has to be warped first.

1. Find matching points on both faces: the 468 face-mesh points from
   [facial_landmarks](../facial_landmarks/README.md), plus 8 on the image border so the background
   moves too.
2. For each frame t between 0 and 1, interpolate the points: `P(t) = (1 - t) P_A + t P_B`.
3. Split the image into triangles with a Delaunay triangulation (computed once, on the average
   shape, so triangles never flip). For every triangle, `cv2.getAffineTransform` maps it from A to
   P(t) and from B to P(t); `cv2.warpAffine` and a triangle mask move the pixels.
4. Blend the two warped images: `(1 - t) A' + t B'`.

`morph_affine.py` is the original idea: only both eyes and the mouth, one affine transform for the
whole image. It is quick and easy to follow, but anything that is not on the line between those
three points (jaw, hair, ears) ghosts, which the comparison shows well.

## Fixes to the original

`original/morph.py` loaded the images from `C:\Users\...`, took the three points as hard-coded pixel
values, warped face B into face A's size without resizing it first, and blended with weights
`1 - i/300` and `(i + 1)/300`, which add up to more than 1, so frames brightened slightly. The points
now come from the face detector and the weights are `(1 - t, t)`.

The sample faces are in `data/faces/` (from the original repository).
