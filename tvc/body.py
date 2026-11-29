"""Cleaned-up body signals for one player, scaled to body size."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pose as P
from .signals import fill_gaps, smooth, speed


@dataclass
class Side:
    shoulder: int
    elbow: int
    wrist: int
    hip: int
    knee: int
    ankle: int


RIGHT = Side(P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, P.R_HIP, P.R_KNEE, P.R_ANKLE)
LEFT = Side(P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, P.L_HIP, P.L_KNEE, P.L_ANKLE)


class Body:
    """Smoothed landmarks plus derived signals.

    Distances are expressed in *torso lengths* (shoulder-centre to hip-centre).
    Unlike shoulder width, torso length barely changes when the player turns.

    view = "side": camera at the side fence; view = "back": camera behind the player.
    """

    def __init__(self, track: P.PoseTrack, hand: str = "right", view: str = "side", min_vis: float = 0.5):
        self.track = track
        self.t = track.t
        self.fps = track.fps
        self.view = view
        self.hand = hand
        self.dom = RIGHT if hand == "right" else LEFT
        self.non = LEFT if hand == "right" else RIGHT
        max_gap = max(1, int(round(0.25 * self.fps)))
        win = max(1, int(round(0.05 * self.fps)) | 1)  # ~50 ms, odd

        img = np.array(track.img, dtype=float)
        world = np.array(track.world, dtype=float)
        low = track.vis < min_vis
        img[low] = np.nan
        world[low] = np.nan
        self.img = smooth(fill_gaps(img, max_gap), win)
        self.world = smooth(fill_gaps(world, max_gap), win)
        self.valid = ~np.isnan(self.img[:, :, 0])  # (N, 33)

        sh_mid = (self.img[:, P.L_SHOULDER] + self.img[:, P.R_SHOULDER]) / 2
        hip_mid = (self.img[:, P.L_HIP] + self.img[:, P.R_HIP]) / 2
        torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
        # torso length changes slowly (distance to camera); use a ~1 s rolling median
        self.torso = _rolling_nanmedian(torso, max(3, int(self.fps)))
        self.sh_mid = sh_mid
        self.hip_mid = hip_mid
        self.ank_mid = (self.img[:, P.L_ANKLE] + self.img[:, P.R_ANKLE]) / 2

        # hand speed relative to the hips, so running to the ball is not mistaken for a swing
        w = self.img[:, self.dom.wrist] - hip_mid
        self.wrist_speed_raw = speed(w, self.t) / self.torso  # torso lengths per second
        self.wrist_speed = smooth(self.wrist_speed_raw, max(1, int(round(0.08 * self.fps)) | 1))

        # leg height: vertical hip-to-feet distance. Drops when the player gets low (knees,
        # hips, wider stance), rises with the leg drive. Visible from the side and from behind.
        # size reference over ~3 s: a trunk lean shortens the torso in the image and must not
        # change leg or rotation measurements
        slow_torso = _rolling_nanmedian(torso, max(3, int(3 * self.fps)))
        slow = max(1, int(round(0.1 * self.fps)) | 1)
        self.leg_height = smooth((self.ank_mid[:, 1] - hip_mid[:, 1]) / slow_torso, slow)
        self.leg_ref = _nanpct(self.leg_height, 95)  # standing tall

        # rotation seen as change of projected shoulder/hip width (best from behind):
        # square to the camera = 0 deg, side-on = 90 deg. Folded: cannot exceed 90 deg.
        self.rot2d = {}
        for name, (a, b) in {"shoulder": (P.L_SHOULDER, P.R_SHOULDER), "hip": (P.L_HIP, P.R_HIP)}.items():
            width = np.abs(self.img[:, b, 0] - self.img[:, a, 0]) / slow_torso
            full = _nanpct(width, 97)
            with np.errstate(invalid="ignore", divide="ignore"):
                self.rot2d[name] = np.degrees(np.arccos(np.clip(width / full, 0.0, 1.0)))

        # trunk lean in the image plane: + = top of the trunk towards image +x
        d = sh_mid - hip_mid
        self.lean_x = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))

    # -- helpers ---------------------------------------------------------
    def window(self, t0: float, t1: float) -> np.ndarray:
        return np.where((self.t >= t0) & (self.t <= t1))[0]

    def index_at(self, t: float) -> int:
        return int(np.argmin(np.abs(self.t - t)))

    def scale_at(self, i: int) -> float:
        return float(self.torso[i])

    def tracked_fraction(self, idx: np.ndarray, joints: list[int]) -> float:
        if len(idx) == 0:
            return 0.0
        return float(self.valid[np.ix_(idx, joints)].all(axis=1).mean())


def _nanpct(x: np.ndarray, q: float) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - half): i + half + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = np.median(seg)
    # fill any remaining NaNs with the global median so divisions stay defined
    if np.isnan(out).all():
        return np.ones_like(x)
    out[np.isnan(out)] = np.nanmedian(out)
    return out
