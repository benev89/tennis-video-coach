"""Run MediaPipe pose tracking over a video and cache the landmarks.

Everything runs locally. The only network access is a one-off download of the
free MediaPipe pose model the first time you run the tool.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# keep MediaPipe's C++ logging quiet
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}

# MediaPipe landmark indices used in this project
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
]


@dataclass
class PoseTrack:
    """Pose landmarks for every analysed frame.

    img:   (N, 33, 2) pixel coordinates, y pointing down
    world: (N, 33, 3) metric 3D estimate from MediaPipe (hip-centred), NaN when missing
    vis:   (N, 33) landmark visibility 0..1 (0 when missing)
    t:     (N,) real time in seconds
    frame_idx: (N,) frame index in the (possibly transcoded) source video
    """

    img: np.ndarray
    world: np.ndarray
    vis: np.ndarray
    t: np.ndarray
    frame_idx: np.ndarray
    fps: float  # effective analysis rate (frames per real second)
    width: int
    height: int
    video_path: str  # the readable video the frame indices refer to

    @property
    def n(self) -> int:
        return len(self.t)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, img=self.img.astype(np.float32), world=self.world.astype(np.float32),
            vis=self.vis.astype(np.float16), t=self.t,
            frame_idx=self.frame_idx, fps=self.fps, width=self.width,
            height=self.height, video_path=self.video_path,
        )

    @classmethod
    def load(cls, path: Path) -> "PoseTrack":
        d = np.load(path, allow_pickle=False)
        return cls(
            img=d["img"].astype(float), world=d["world"].astype(float), vis=d["vis"].astype(float), t=d["t"],
            frame_idx=d["frame_idx"], fps=float(d["fps"]), width=int(d["width"]),
            height=int(d["height"]), video_path=str(d["video_path"]),
        )


def ensure_model(variant: str, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"pose_landmarker_{variant}.task"
    if not path.exists():
        print(f"Downloading the free MediaPipe pose model ({variant}) once ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.replace(path)
    return path


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def readable_video(video: Path, cache_dir: Path) -> Path:
    """Return a path OpenCV can decode; transcode iPhone HEVC to H.264 if needed."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if ok:
        return video
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{video.stem}_h264.mp4"
    if not out.exists():
        print("OpenCV cannot decode this file directly (probably HEVC). Converting it once with the bundled ffmpeg ...")
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-an", str(out)]
        subprocess.run(cmd, check=True)
    return out


def _pick_player(poses, width: int, height: int, prev_hip) -> int:
    """Choose the filming player: the biggest person (closest to the camera), but stay with the
    person tracked in the previous frame if two candidates are of similar size."""
    if len(poses) == 1:
        return 0
    sizes, hips = [], []
    for lms in poses:
        sh = np.array([(lms[L_SHOULDER].x + lms[R_SHOULDER].x) / 2 * width, (lms[L_SHOULDER].y + lms[R_SHOULDER].y) / 2 * height])
        hp = np.array([(lms[L_HIP].x + lms[R_HIP].x) / 2 * width, (lms[L_HIP].y + lms[R_HIP].y) / 2 * height])
        sizes.append(float(np.linalg.norm(sh - hp)))
        hips.append(hp)
    best = int(np.argmax(sizes))
    if prev_hip is not None:
        near = int(np.argmin([np.linalg.norm(h - prev_hip) for h in hips]))
        if near != best and sizes[near] >= 0.8 * sizes[best]:
            return near
    return best


def _cache_key(video: Path, variant: str, max_fps: float, slowmo: float) -> str:
    st = video.stat()
    raw = f"{video.resolve()}|{st.st_size}|{int(st.st_mtime)}|{variant}|{max_fps}|{slowmo}|v2"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def extract_pose(
    video: Path,
    cache_dir: Path,
    models_dir: Path,
    variant: str = "heavy",
    max_fps: float = 60.0,
    slowmo_factor: float = 1.0,
    max_seconds: float | None = None,
    progress: bool = True,
) -> PoseTrack:
    """Track one player through the whole video. Results are cached per video."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(video, variant, max_fps, slowmo_factor)
    cache_file = cache_dir / f"{video.stem}_{key}.npz"
    if max_seconds is None and cache_file.exists():
        return PoseTrack.load(cache_file)

    src = readable_video(video, cache_dir)
    model = ensure_model(variant, models_dir)
    cap = cv2.VideoCapture(str(src))
    file_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    real_fps = file_fps * slowmo_factor  # frames per real-world second
    stride = max(1, int(round(real_fps / max_fps)))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,  # rally footage: the opponent can be in the picture too
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    imgs, worlds, viss, ts, idxs = [], [], [], [], []
    nan_img = np.full((33, 2), np.nan)
    nan_world = np.full((33, 3), np.nan)
    frame_i = 0
    prev_hip = None
    limit = int(max_seconds * real_fps) if max_seconds else None
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok = cap.grab()
            if not ok or (limit is not None and frame_i >= limit):
                break
            if frame_i % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round(frame_i * 1000.0 / file_fps))
                res = landmarker.detect_for_video(image, ts_ms)
                if res.pose_landmarks:
                    k = _pick_player(res.pose_landmarks, width, height, prev_hip)
                    lms = res.pose_landmarks[k]
                    wl = res.pose_world_landmarks[k]
                    imgs.append(np.array([[p.x * width, p.y * height] for p in lms]))
                    prev_hip = imgs[-1][[L_HIP, R_HIP]].mean(axis=0)
                    worlds.append(np.array([[p.x, p.y, p.z] for p in wl]))
                    viss.append(np.array([p.visibility if p.visibility is not None else 1.0 for p in lms]))
                else:
                    imgs.append(nan_img)
                    worlds.append(nan_world)
                    viss.append(np.zeros(33))
                ts.append(frame_i / real_fps)
                idxs.append(frame_i)
                if progress and len(ts) % 300 == 0:
                    pct = f" ({100 * frame_i / total:.0f}%)" if total > 0 else ""
                    print(f"  tracked {len(ts)} frames{pct}")
            frame_i += 1
    cap.release()
    if not ts:
        raise RuntimeError(f"No frames could be read from {video}")

    track = PoseTrack(
        img=np.array(imgs), world=np.array(worlds), vis=np.array(viss),
        t=np.array(ts), frame_idx=np.array(idxs), fps=real_fps / stride,
        width=width, height=height, video_path=str(src),
    )
    if max_seconds is None:
        track.save(cache_file)
    return track
