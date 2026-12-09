"""Dense optical flow (Farneback): a motion vector for every pixel, shown as hue = direction, value = speed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from cv_helpers import close, grid, load, show, wait

# a classic optical-flow test pair (small camera/object motion between frames)
f1 = load("rubberwhale1.png")
f2 = load("rubberwhale2.png")
g1, g2 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)

flow = cv2.calcOpticalFlowFarneback(g1, g2, None, pyr_scale=0.5, levels=3, winsize=15,
                                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
hsv = np.zeros_like(f1)
hsv[..., 0] = ang * 180 / np.pi / 2
hsv[..., 1] = 255
hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

arrows = f2.copy()
step = 16
for y in range(step // 2, g1.shape[0], step):
    for x in range(step // 2, g1.shape[1], step):
        dx, dy = flow[y, x]
        if np.hypot(dx, dy) > 0.5:
            cv2.arrowedLine(arrows, (x, y), (int(x + dx * 4), int(y + dy * 4)), (0, 255, 0), 1, tipLength=0.3)

# warp frame 2 back with the flow: a good flow makes it line up with frame 1
h, w = g1.shape
grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
warped = cv2.remap(f2, (grid_x + flow[..., 0]).astype(np.float32), (grid_y + flow[..., 1]).astype(np.float32),
                   cv2.INTER_LINEAR)
err_before = cv2.absdiff(f1, f2).mean()
err_after = cv2.absdiff(f1, warped).mean()
print(f"mean |frame1 - frame2| = {err_before:.2f}, after flow warp = {err_after:.2f}; max speed {mag.max():.1f} px")
show("Dense flow", grid([f1, flow_vis, arrows, warped], ["frame 1", "flow (hue=direction)", "vectors x4",
                                                         "frame 2 warped to frame 1"], cols=2, cell_width=400))
wait(0)
close()
