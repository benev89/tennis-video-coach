"""Skeleton drawings: annotated video, keyframe strips and the quick pose check."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pose as P

GREEN = (0, 220, 0)
YELLOW = (0, 230, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, scale: float = 1.0, color=GREEN) -> None:
    import cv2

    for a, b in P.SKELETON:
        if not (np.isnan(pts[a]).any() or np.isnan(pts[b]).any()):
            cv2.line(frame, tuple(int(v * scale) for v in pts[a]), tuple(int(v * scale) for v in pts[b]),
                     color, max(2, int(3 * scale)), cv2.LINE_AA)
    for j in sorted({j for pair in P.SKELETON for j in pair}):
        if not np.isnan(pts[j]).any():
            cv2.circle(frame, tuple(int(v * scale) for v in pts[j]), max(3, int(5 * scale)), YELLOW, -1, cv2.LINE_AA)


def _label(frame, text, y, color=WHITE, size=0.8):
    import cv2

    cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def write_annotated_video(track: P.PoseTrack, img_pts: np.ndarray, rows: list[dict], out: Path,
                          max_height: int = 720) -> None:
    """Every analysed frame with skeleton and stroke labels, playable in real time (H.264)."""
    import cv2
    import imageio_ffmpeg

    scale = min(1.0, max_height / track.height)
    w = int(track.width * scale) // 2 * 2
    h = int(track.height * scale) // 2 * 2
    writer = imageio_ffmpeg.write_frames(str(out), (w, h), fps=track.fps, codec="libx264",
                                         pix_fmt_in="rgb24", quality=6, macro_block_size=2)
    writer.send(None)
    cap = cv2.VideoCapture(track.video_path)
    wanted = {int(f): k for k, f in enumerate(track.frame_idx)}
    frame_i = 0
    last = int(track.frame_idx[-1])
    while frame_i <= last:
        ok = cap.grab()
        if not ok:
            break
        if frame_i in wanted:
            k = wanted[frame_i]
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = cv2.resize(frame, (w, h))
            draw_skeleton(frame, img_pts[k], scale)
            t = track.t[k]
            active = next((r for r in rows if r["t_contact"] - 1.0 <= t <= r["t_contact"] + 0.5), None)
            if active:
                _label(frame, f"#{active['stroke_no']} {active['type']}", 34, YELLOW)
                if abs(t - active["t_contact"]) <= 0.5 / track.fps + 1e-6:
                    _label(frame, f"contact ({active['contact_source']})", 68, YELLOW)
            if np.isnan(img_pts[k, P.L_HIP]).any():
                _label(frame, "pose lost", h - 20, RED, 0.7)
            writer.send(np.ascontiguousarray(frame[:, :, ::-1]))
        frame_i += 1
    cap.release()
    writer.close()


def _read_frame(cap, frame_index: int):
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    return frame if ok else None


def keyframe_strip(track: P.PoseTrack, img_pts: np.ndarray, t_contact: float, stroke: str, out: Path,
                   height: int = 420) -> Path | None:
    """Three panels (preparation, contact, finish) cropped around the player."""
    import cv2

    if not track.video_path or not Path(track.video_path).exists():
        return None
    offsets = [(-0.6, "loading"), (0.0, "contact"), (0.3, "finish")] if stroke == "serve" else \
              [(-0.45, "backswing"), (0.0, "contact"), (0.3, "finish")]
    cap = cv2.VideoCapture(track.video_path)
    panels = []
    for dt, name in offsets:
        k = int(np.argmin(np.abs(track.t - (t_contact + dt))))
        frame = _read_frame(cap, track.frame_idx[k])
        if frame is None:
            continue
        pts = img_pts[k]
        draw_skeleton(frame, pts)
        valid = pts[~np.isnan(pts).any(axis=1)]
        if len(valid):
            x0, y0 = valid.min(axis=0)
            x1, y1 = valid.max(axis=0)
            pad = 0.45 * max(x1 - x0, y1 - y0)
            x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
            x1, y1 = int(min(track.width, x1 + pad)), int(min(track.height, y1 + pad))
            frame = frame[y0:y1, x0:x1]
        f = height / frame.shape[0]
        frame = cv2.resize(frame, (max(1, int(frame.shape[1] * f)), height))
        _label(frame, name, 30, YELLOW, 0.8)
        panels.append(frame)
    cap.release()
    if not panels:
        return None
    cv2.imwrite(str(out), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def pose_check(track: P.PoseTrack, out: Path) -> float:
    """Short overlay video to check tracking before a full analysis. Returns tracked share."""
    write_annotated_video(track, track.img, [], out)
    return float((~np.isnan(track.img[:, P.L_HIP, 0])).mean())
