"""Synthetic 3D player that performs strokes with known technique parameters.

Used to test the measurement + rule pipeline end to end without real video.
World: metres, y down, x = towards the net, z = depth away from a side camera.
"""

from __future__ import annotations

import numpy as np

from tvc import pose as P
from tvc.pose import PoseTrack

PPM = 300.0  # pixels per metre in the synthetic side camera
CX, CY = 600.0, 500.0
TORSO = 0.5
UPPER = LOWER = 0.29


def _ease(a, b, u):
    u = np.clip(u, 0.0, 1.0)
    s = 0.5 - 0.5 * np.cos(np.pi * u)
    return a + (b - a) * s


def _lerp_keys(keys, t):
    """keys: list of (time, value[, mode]). The mode of a key applies to the segment ending there:
    'ease' (default, stops at both ends), 'accel' (fastest at the end, i.e. into contact),
    'decel' (fastest at the start, i.e. out of contact)."""
    for k0, k1 in zip(keys[:-1], keys[1:]):
        t0, v0 = k0[0], np.asarray(k0[1], float)
        t1, v1 = k1[0], np.asarray(k1[1], float)
        mode = k1[2] if len(k1) > 2 else "ease"
        if t <= t1:
            u = float(np.clip((t - t0) / (t1 - t0), 0, 1))
            if mode == "accel":
                return v0 + (v1 - v0) * u**2
            if mode == "decel":
                return v0 + (v1 - v0) * (1 - (1 - u) ** 2)
            return _ease(v0, v1, u)
    return np.asarray(keys[-1][1], float)


def _elbow(shoulder, wrist, bend_dir):
    d = wrist - shoulder
    dist = np.linalg.norm(d)
    dist = min(dist, UPPER + LOWER - 1e-6)
    mid = shoulder + d / 2
    h = np.sqrt(max(0.0, UPPER**2 - (dist / 2) ** 2))
    perp = bend_dir - d * (bend_dir @ d) / max(dist**2, 1e-9)
    n = np.linalg.norm(perp)
    perp = perp / n if n > 1e-9 else np.array([0, 0, 1.0])
    return mid + h * perp


def _pose_frame(yaw_sh, yaw_hip, knee_flex, rwrist_rel, lwrist_rel, x_off=0.0, hop=0.0, lw_from_shoulder=True):
    """Return (33,3) world-like coords (hip-centred plus x offset) for one frame."""
    pts = np.full((33, 3), np.nan)
    phi = np.radians(knee_flex)
    hip_drop = 2 * 0.45 * (1 - np.cos(phi / 2))
    hip_c = np.array([x_off, hip_drop - hop, 0.0])

    def lateral(yaw):  # left->right direction; yaw=0 -> along +z (profile to the camera)
        a = np.radians(yaw)
        return np.array([np.sin(a), 0.0, np.cos(a)])

    lh = hip_c - 0.15 * lateral(yaw_hip)
    rh = hip_c + 0.15 * lateral(yaw_hip)
    sh_c = hip_c + np.array([0, -TORSO, 0])
    ls = sh_c - 0.2 * lateral(yaw_sh)
    rs = sh_c + 0.2 * lateral(yaw_sh)
    for hip, knee_i, ankle_i, hip_i in ((lh, P.L_KNEE, P.L_ANKLE, P.L_HIP), (rh, P.R_KNEE, P.R_ANKLE, P.R_HIP)):
        knee = hip + 0.45 * np.array([np.sin(phi / 2), np.cos(phi / 2), 0])
        ankle = knee + 0.45 * np.array([-np.sin(phi / 2), np.cos(phi / 2), 0])
        pts[hip_i], pts[knee_i], pts[ankle_i] = hip, knee, ankle
    pts[P.L_SHOULDER], pts[P.R_SHOULDER] = ls, rs
    rw = sh_c + np.asarray(rwrist_rel)
    lw = (ls if lw_from_shoulder else sh_c) + np.asarray(lwrist_rel)
    pts[P.R_WRIST], pts[P.L_WRIST] = rw, lw
    pts[P.R_ELBOW] = _elbow(rs, rw, np.array([0, 0.3, 1.0]))
    pts[P.L_ELBOW] = _elbow(ls, lw, np.array([0, 0.3, -1.0]))
    pts[P.NOSE] = sh_c + np.array([0.05, -0.25, 0])
    return pts


def forehand(tr, good=True):
    """tr = time relative to contact (s)."""
    turn = 95 if good else 20
    hip_turn = 50 if good else 10
    knee = 35 if good else 4
    yaw_sh = _lerp_keys([(-1.0, [0]), (-0.35, [-turn]), (0.0, [10]), (0.45, [40]), (0.8, [0])], tr)[0]
    yaw_hip = _lerp_keys([(-1.0, [0]), (-0.35, [-hip_turn]), (0.0, [5]), (0.45, [15]), (0.8, [0])], tr)[0]
    kf = _lerp_keys([(-1.0, [5]), (-0.4, [knee]), (0.0, [knee * 0.6]), (0.5, [5]), (0.8, [5])], tr)[0]
    contact_x = 0.25 if good else -0.18
    finish = [0.05, -0.35, -0.3] if good else [contact_x + 0.12, 0.38, 0.1]
    back = [-0.55, 0.15, 0.6] if good else [-0.75, 0.1, 0.6]
    rw = _lerp_keys([(-1.0, [0.2, 0.4, 0.3]), (-0.3, back),
                     (0.0, [contact_x, 0.55, 0.3], "accel"), (0.4, finish, "decel"), (0.5, finish), (0.8, [0.2, 0.4, 0.3])], tr)
    # free arm, relative to the left shoulder: good = extended up and out, bad = tucked at the chest
    out = [0.245, 0.0, -0.49] if good else [0.15, 0.1, -0.15]
    ready = [0.05, 0.5, 0.0]  # hanging straight down
    lw = _lerp_keys([(-1.0, ready), (-0.6, out), (-0.15, out), (0.2, [0.1, 0.35, 0.1]), (0.8, ready)], tr)
    return yaw_sh, yaw_hip, kf, rw, lw


def serve(tr, good=True):
    knee = 45 if good else 6
    kf = _lerp_keys([(-1.6, [3]), (-0.5, [knee]), (-0.1, [5]), (0.8, [3])], tr)[0]
    contact = [0.15, -0.56, 0.05] if good else [0.15, -0.40, 0.27]
    rw = _lerp_keys([(-1.6, [0.1, 0.45, 0.2]), (-0.6, [-0.1, -0.35, 0.3]), (-0.25, [-0.1, 0.1, 0.25]),
                     (0.0, contact, "accel"), (0.4, [0.4, 0.5, -0.2], "decel"), (0.8, [0.1, 0.45, 0.2])], tr)
    toss_up = [0.15, -0.6, -0.05] if good else [0.15, -0.2, -0.2]
    lw = _lerp_keys([(-1.6, [0.1, 0.45, -0.2]), (-0.8, toss_up), (-0.25, toss_up),
                     (0.05, [0.05, 0.4, -0.25]), (0.8, [0.1, 0.45, -0.2])], tr)
    yaw = _lerp_keys([(-1.6, [-60]), (-0.5, [-100]), (0.0, [0]), (0.4, [20]), (0.8, [-60])], tr)[0]
    return yaw, yaw, kf, rw, lw


def make_track(kind="forehand", good=True, n_strokes=8, gap=None, fps=60.0, noise=0.004, seed=0, rally=False):
    rng = np.random.default_rng(seed)
    gap = gap or (3.0 if kind == "serve" else 2.0)
    total = gap * (n_strokes + 1)
    t = np.arange(0, total, 1 / fps)
    contacts = [gap * (k + 1) for k in range(n_strokes)]
    world = np.zeros((len(t), 33, 3))
    for i, ti in enumerate(t):
        c = min(contacts, key=lambda x: abs(x - ti))
        tr = ti - c
        tr = float(np.clip(tr, -1.6 if kind == "serve" else -1.0, 0.8))
        if kind == "serve":
            ys, yh, kf, rw, lw = serve(tr, good)
        elif kind == "backhand":
            ys, yh, kf, rw, _ = forehand(tr, good)
            rw = rw * np.array([1, 1, -1])
            ys, yh = -ys, -yh
            lw = rw + np.array([0.0, 0.03, 0.04])
            lw_sh = False
        else:
            ys, yh, kf, rw, lw = forehand(tr, good)
        if kind != "backhand":
            lw_sh = kind != "serve"
        x_off, hop = 0.0, 0.0
        if rally:
            # side-to-side movement plus a split-step hop ~0.9 s before contact
            x_off = 0.0
            hop = 0.08 * max(0.0, 1 - abs(tr + 0.9) / 0.08) if good else 0.0
        world[i] = _pose_frame(ys, yh, kf, rw, lw, x_off, hop, lw_sh)
        if rally and good:
            # lateral shuffle in the back view = image x; emulate by moving along z
            world[i, :, 2] += 0.6 * np.sin(2 * np.pi * ti / gap)
    world += rng.normal(0, noise, world.shape)
    img = np.stack([CX + PPM * world[:, :, 0], CY + PPM * world[:, :, 1]], axis=-1)
    vis = np.ones((len(t), 33))
    return PoseTrack(img=img, world=world, vis=vis, t=t, frame_idx=np.arange(len(t)), fps=fps,
                     width=1200, height=900, video_path=""), contacts


def make_back_view_track(good=True, **kw):
    """Same motion, but the camera looks from behind: image x = world z."""
    track, contacts = make_track(rally=True, good=good, **kw)
    w = track.world
    track.img = np.stack([CX + PPM * w[:, :, 2], CY + PPM * w[:, :, 1]], axis=-1)
    return track, contacts
