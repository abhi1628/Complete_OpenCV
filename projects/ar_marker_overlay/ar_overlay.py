"""Augmented reality with an ArUco marker board: estimate camera pose every frame and render 3-D content.

What it does
  1. builds a 3x2 ArUco GridBoard (5x5-bit markers) and knows each corner's 3-D position (metres)
  2. renders a test video of that board seen by a moving virtual camera (known ground-truth pose),
     or reads your webcam / video of a printed board
  3. per frame: detectMarkers -> board.matchImagePoints -> solvePnP -> camera pose
  4. draws the coordinate axes, a 3-D cube standing on the board and a picture mapped onto it
  5. on the synthetic video, reports pose error against the ground truth (degrees and millimetres)

Usage
  python ar_overlay.py                         # synthetic video, headless-friendly
  python ar_overlay.py --print-board           # save board.png to print (A4, ~14 cm wide)
  python ar_overlay.py --source 0 --fx 900     # live: webcam + approximate focal length in pixels
Calibrate with 16_camera_calibration_and_3d/01_calibrate_camera.py for accurate live results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from cv_helpers import close, load, max_frames, open_video, output_dir, show, show_frame, video_writer, wait

MARKER = 0.04      # marker side, metres
GAP = 0.01         # gap between markers, metres
COLS, ROWS = 3, 2
BOARD_W = COLS * MARKER + (COLS - 1) * GAP   # 0.14 m
BOARD_H = ROWS * MARKER + (ROWS - 1) * GAP   # 0.09 m
PX_PER_M = 4000    # texture resolution of the rendered board

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
BOARD = cv2.aruco.GridBoard((COLS, ROWS), MARKER, GAP, DICT)
DETECTOR = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())


def board_texture(margin_m: float = 0.01) -> np.ndarray:
    """Draw the board ourselves so pixel <-> metre mapping is exact (origin = board's top-left)."""
    w = int((BOARD_W + 2 * margin_m) * PX_PER_M)
    h = int((BOARD_H + 2 * margin_m) * PX_PER_M)
    tex = np.full((h, w), 255, np.uint8)
    side = int(MARKER * PX_PER_M)
    for corners, marker_id in zip(BOARD.getObjPoints(), BOARD.getIds().ravel()):
        x0 = int((corners[0][0] + margin_m) * PX_PER_M)
        y0 = int((corners[0][1] + margin_m) * PX_PER_M)
        tex[y0:y0 + side, x0:x0 + side] = cv2.aruco.generateImageMarker(DICT, int(marker_id), side)
    return cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR), margin_m


def look_at(cam_pos, target=(BOARD_W / 2, BOARD_H / 2, 0.0), up=(0, -1, 0)):
    """rvec, tvec of a camera at cam_pos looking at target (world = board frame, Z out of the board)."""
    cam_pos, target, up = (np.asarray(v, np.float64) for v in (cam_pos, target, up))
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])          # rows = camera axes in world coords -> world-to-camera rotation
    t = -R @ cam_pos
    return cv2.Rodrigues(R)[0], t.reshape(3, 1)


def render_frames(K, size=(960, 540), n=150):
    """Yield (frame, rvec_true, tvec_true) for a camera orbiting above the board."""
    tex, margin = board_texture()
    background = cv2.resize(cv2.GaussianBlur(load("board.jpg"), (0, 0), 4), size)
    background = cv2.convertScaleAbs(background, alpha=0.55, beta=30)
    # texture pixel (u, v) -> board metres (X, Y, 0)
    S = np.array([[1 / PX_PER_M, 0, -margin], [0, 1 / PX_PER_M, -margin], [0, 0, 1]])
    for k in range(n):
        a = 2 * np.pi * k / n
        cam = (BOARD_W / 2 + 0.12 * np.cos(a), BOARD_H / 2 + 0.08 * np.sin(a), -(0.28 + 0.06 * np.sin(2 * a)))
        rvec, tvec = look_at(cam)
        R = cv2.Rodrigues(rvec)[0]
        H = K @ np.column_stack([R[:, 0], R[:, 1], tvec.ravel()]) @ S    # plane homography
        warped = cv2.warpPerspective(tex, H, size, flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), H, size)
        frame = background.copy()
        frame[mask > 0] = warped[mask > 0]
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        noise = np.random.default_rng(k).normal(0, 3, frame.shape)
        yield np.clip(frame + noise, 0, 255).astype(np.uint8), rvec, tvec


def estimate_pose(frame, K, dist):
    corners, ids, _ = DETECTOR.detectMarkers(frame)
    if ids is None or len(ids) == 0:
        return None, corners, ids
    obj_pts, img_pts = BOARD.matchImagePoints(corners, ids)
    if obj_pts is None or len(obj_pts) < 4:
        return None, corners, ids
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)  # planar target
    return ((rvec, tvec) if ok else None), corners, ids


def draw_ar(frame, K, dist, rvec, tvec, picture):
    # picture mapped onto the board plane (Z = 0)
    ph, pw = picture.shape[:2]
    quad3d = np.float32([[0, 0, 0], [BOARD_W, 0, 0], [BOARD_W, BOARD_H, 0], [0, BOARD_H, 0]])
    quad2d, _ = cv2.projectPoints(quad3d, rvec, tvec, K, dist)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), quad2d.reshape(4, 2))
    warped = cv2.warpPerspective(picture, H, (frame.shape[1], frame.shape[0]))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), H, (frame.shape[1], frame.shape[0]))
    frame[mask > 0] = cv2.addWeighted(frame, 0.35, warped, 0.65, 0)[mask > 0]

    # cube standing on the board centre; -Z points out of the board towards the camera
    s = 0.04
    cx, cy = BOARD_W / 2 - s / 2, BOARD_H / 2 - s / 2
    cube = np.float32([[cx, cy, 0], [cx + s, cy, 0], [cx + s, cy + s, 0], [cx, cy + s, 0],
                       [cx, cy, -s], [cx + s, cy, -s], [cx + s, cy + s, -s], [cx, cy + s, -s]])
    p, _ = cv2.projectPoints(cube, rvec, tvec, K, dist)
    p = p.reshape(-1, 2).astype(np.int32)
    cv2.drawContours(frame, [p[:4]], -1, (0, 180, 0), -1)
    for i, j in zip(range(4), range(4, 8)):
        cv2.line(frame, tuple(p[i]), tuple(p[j]), (255, 120, 0), 3, cv2.LINE_AA)
    cv2.drawContours(frame, [p[4:]], -1, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.drawFrameAxes(frame, K, dist, rvec, tvec, 0.03, 2)
    return frame


def pose_error(rvec, tvec, rvec_true, tvec_true):
    R, Rt = cv2.Rodrigues(rvec)[0], cv2.Rodrigues(rvec_true)[0]
    angle = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1)))
    return angle, 1000 * float(np.linalg.norm(tvec.ravel() - tvec_true.ravel()))


def main(argv=None):
    p = argparse.ArgumentParser(description="ArUco board augmented reality")
    p.add_argument("--source", help="camera index or video of a printed board (default: synthetic video)")
    p.add_argument("--fx", type=float, default=None, help="focal length in pixels for live video")
    p.add_argument("--print-board", action="store_true", help="save a printable board.png and exit")
    a = p.parse_args(argv)
    out = output_dir("ar_overlay")

    if a.print_board:
        tex, _ = board_texture()
        cv2.imwrite(str(out / "board.png"), tex)
        print(f"saved {out / 'board.png'}; print it so the board is {BOARD_W * 100:.0f} cm wide")
        return

    picture = cv2.resize(load("originals/avengers.png"), (420, 270), interpolation=cv2.INTER_AREA)
    dist = np.zeros(5)
    if a.source is None:
        size = (960, 540)
        K = np.array([[800.0, 0, size[0] / 2], [0, 800.0, size[1] / 2], [0, 0, 1]])
        frames = render_frames(K, size, n=max_frames(150) or 150)
    else:
        cap = open_video(a.source)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = a.fx or 0.9 * w   # rough guess for a typical webcam
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        frames = ((fr, None, None) for fr in iter(lambda: cap.read()[1], None))
        size = (w, h)

    writer = video_writer(out / "ar_overlay.mp4", 25, size)
    errors, found = [], 0
    limit, i = max_frames(), 0
    for frame, r_true, t_true in frames:
        i += 1
        pose, corners, ids = estimate_pose(frame, K, dist)
        vis = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        if pose is not None:
            found += 1
            rvec, tvec = pose
            draw_ar(vis, K, dist, rvec, tvec, picture)
            dist_cm = 100 * float(np.linalg.norm(tvec))
            text = f"markers {len(ids)}  distance {dist_cm:.1f} cm"
            if r_true is not None:
                errors.append(pose_error(rvec, tvec, r_true, t_true))
                text += f"  err {errors[-1][0]:.2f} deg / {errors[-1][1]:.1f} mm"
            cv2.putText(vis, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        writer.write(vis)
        show_frame("AR overlay (q to quit)", vis, i, save_every=50)
        if wait(1) == ord("q") or (limit and i >= limit):
            break
    writer.release()
    close()
    print(f"pose found in {found}/{i} frames -> {out / 'ar_overlay.mp4'}")
    if errors:
        e = np.array(errors)
        print(f"pose error vs ground truth: rotation median {np.median(e[:, 0]):.2f} deg (max {e[:, 0].max():.2f}), "
              f"translation median {np.median(e[:, 1]):.1f} mm (max {e[:, 1].max():.1f})")
        show("AR last frame", vis)


if __name__ == "__main__":
    main()
