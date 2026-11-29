"""Synthetic 3D player that performs strokes with known technique parameters.

Used to test the measurement + rule pipeline end to end without real video.
World: metres, y down, x = towards the net, z = lateral (player's right = +z at yaw 0).
Side camera sees x/y. Back camera (behind the player) sees z/y.

Every technique aspect is a parameter, so single faults can be injected:
make_track("serve", faults={"serve_no_upward_drive"}) changes only that aspect.
"""

from __future__ import annotations

import numpy as np

from tvc import pose as P
from tvc.pose import PoseTrack

PPM = 300.0  # pixels per metre in the synthetic camera
CX, CY = 600.0, 500.0
TORSO = 0.5
UPPER = LOWER = 0.29

# ---------------------------------------------------------------- parameters
SERVE_GOOD = dict(knee=45, knee_at_contact=5, hop=0.12, pause=0.1, toss_up=[0.15, -0.6, -0.05], toss_drop=-0.25,
                  tilt=30, turn=100, contact=[0.15, -0.56, 0.05], landing=0.5)
SERVE_FAULTS = {
    "serve_no_knee_bend": dict(knee=6),
    "serve_no_upward_drive": dict(knee_at_contact=40, hop=0.0),
    "serve_long_pause": dict(pause=0.9),
    "serve_no_shoulder_tilt": dict(tilt=0),
    "serve_no_trunk_rotation": dict(turn=20),
    "serve_toss_arm_passive": dict(toss_up=[0.15, -0.2, -0.2]),
    "serve_toss_arm_drops_early": dict(toss_drop=-0.75),
    "serve_bent_arm_contact": dict(contact=[0.15, -0.40, 0.27]),
    "serve_contact_behind": dict(contact=[-0.3, -0.48, 0.05]),
    "serve_no_forward_landing": dict(landing=0.0),
}
GS_GOOD = dict(turn=95, hip_turn=50, knee=35, contact_x=0.25, contact_z=0.3, free="out", finish="high",
               lean_back=0, back=[-0.55, 0.15, 0.6], hips_first=True, prep_start=-1.0,
               approach=0.6, recovery=0.6, hop=0.08)
GS_FAULTS = {
    "gs_no_unit_turn": dict(turn=20, hip_turn=15),
    "gs_no_hip_rotation": dict(hip_turn=10),
    "gs_legs_static": dict(knee=4),
    "gs_falling_back": dict(lean_back=28),
    "gs_late_contact": dict(contact_x=-0.18),
    "gs_jammed": dict(contact_z=0.08),
    "fh_free_arm_passive": dict(free="tucked"),
    "gs_blocked_follow_through": dict(finish="blocked"),
    "gs_sequence_reversed": dict(hips_first=False),
    "fw_no_split_step": dict(hop=0.0),
    "fw_feet_planted": dict(approach=0.0),
    "fw_no_recovery": dict(recovery=0.0),
}


def params(kind: str, faults: set[str] | None = None, good: bool = True) -> dict:
    base = dict(SERVE_GOOD if kind == "serve" else GS_GOOD)
    table = SERVE_FAULTS if kind == "serve" else GS_FAULTS
    chosen = set(table) if not good else set(faults or ())
    for f in chosen:
        base.update(table[f])
    return base


# ---------------------------------------------------------------- interpolation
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
            u = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))
            if mode == "accel":
                return v0 + (v1 - v0) * u**2
            if mode == "decel":
                return v0 + (v1 - v0) * (1 - (1 - u) ** 2)
            return _ease(v0, v1, u)
    return np.asarray(keys[-1][1], float)


def _k(keys, t):
    return float(_lerp_keys([(a, [b]) for a, b in keys], t)[0])


# ---------------------------------------------------------------- skeleton
def _elbow(shoulder, wrist, bend_dir):
    d = wrist - shoulder
    dist = min(np.linalg.norm(d), UPPER + LOWER - 1e-6)
    mid = shoulder + d / 2
    h = np.sqrt(max(0.0, UPPER**2 - (dist / 2) ** 2))
    perp = bend_dir - d * (bend_dir @ d) / max(np.linalg.norm(d) ** 2, 1e-9)
    n = np.linalg.norm(perp)
    perp = perp / n if n > 1e-9 else np.array([0, 0, 1.0])
    return mid + h * perp


def _lateral(yaw):  # left->right direction; yaw=0 -> along +z
    a = np.radians(yaw)
    return np.array([np.sin(a), 0.0, np.cos(a)])


def _pose_frame(yaw_sh, yaw_hip, knee_flex, rw_rel, lw_rel, lw_from_shoulder=True, x_off=0.0, z_off=0.0,
                lift=0.0, tilt=0.0, lean_back=0.0, elbow_up=False):
    """(33,3) coordinates for one frame. lift = whole body up (hop/jump), tilt = right shoulder lower (deg),
    lean_back = trunk leaning away from the net (deg)."""
    pts = np.full((33, 3), np.nan)
    phi = np.radians(knee_flex)
    hip_drop = 2 * 0.45 * (1 - np.cos(phi / 2))
    hip_c = np.array([x_off, hip_drop - lift, z_off])
    lb = np.radians(lean_back)
    sh_c = hip_c + np.array([-TORSO * np.sin(lb), -TORSO * np.cos(lb), 0])
    lh = hip_c - 0.15 * _lateral(yaw_hip)
    rh = hip_c + 0.15 * _lateral(yaw_hip)
    tl = 0.2 * np.sin(np.radians(tilt))
    ls = sh_c - 0.2 * _lateral(yaw_sh) + np.array([0, -tl, 0])
    rs = sh_c + 0.2 * _lateral(yaw_sh) + np.array([0, tl, 0])
    for hip, knee_i, ankle_i, hip_i in ((lh, P.L_KNEE, P.L_ANKLE, P.L_HIP), (rh, P.R_KNEE, P.R_ANKLE, P.R_HIP)):
        knee = hip + 0.45 * np.array([np.sin(phi / 2), np.cos(phi / 2), 0])
        ankle = knee + 0.45 * np.array([-np.sin(phi / 2), np.cos(phi / 2), 0])
        pts[hip_i], pts[knee_i], pts[ankle_i] = hip, knee, ankle
    pts[P.L_SHOULDER], pts[P.R_SHOULDER] = ls, rs
    rw = sh_c + np.asarray(rw_rel)
    lw = (ls if lw_from_shoulder else sh_c) + np.asarray(lw_rel)
    pts[P.R_WRIST], pts[P.L_WRIST] = rw, lw
    # serve: the elbow points up/out in the racket drop; groundstrokes: down/out
    pts[P.R_ELBOW] = _elbow(rs, rw, np.array([0, -1.0, 0.6]) if elbow_up else np.array([0, 0.3, 1.0]))
    pts[P.L_ELBOW] = _elbow(ls, lw, np.array([0, 0.3, -1.0]))
    pts[P.NOSE] = sh_c + np.array([0.05, -0.25, 0])
    return pts


# ---------------------------------------------------------------- strokes
def forehand(tr, p):
    """tr = time relative to contact (s). Returns kwargs for _pose_frame."""
    ps = p["prep_start"]
    bs = max(-0.3, ps + 0.25)  # end of backswing
    sh_keys = [(-1.0, 0), (ps, 0), (bs, -p["turn"]), (0.0, 10), (0.45, 40), (1.0, 0)]
    if p["hips_first"]:
        hip_keys = [(-1.0, 0), (ps, 0), (bs, -p["hip_turn"]), (-0.08, 5), (0.45, 15), (1.0, 0)]
    else:
        sh_keys = [(-1.0, 0), (ps, 0), (bs, -p["turn"]), (-0.1, 10), (0.45, 40), (1.0, 0)]
        hip_keys = [(-1.0, 0), (ps, 0), (bs, -p["hip_turn"]), (0.05, 5), (0.45, 15), (1.0, 0)]
    yaw_sh, yaw_hip = _k(sh_keys, tr), _k(hip_keys, tr)
    knee = _k([(-1.0, 5), (-0.4, p["knee"]), (0.0, p["knee"] * 0.6), (0.5, 5), (1.0, 5)], tr)
    cx, cz = p["contact_x"], p["contact_z"]
    finish = {"high": [0.05, -0.35, -0.3], "blocked": [cx + 0.12, 0.38, cz - 0.15]}[p["finish"]]
    rw = _lerp_keys([(-1.0, [0.2, 0.4, 0.3]), (ps, [0.2, 0.4, 0.3]), (bs, p["back"]),
                     (0.0, [cx, 0.55, cz], "accel"), (0.4, finish, "decel"), (0.5, finish),
                     (1.0, [0.2, 0.4, 0.3])], tr)
    out = [0.245, 0.0, -0.49] if p["free"] == "out" else [0.15, 0.1, -0.15]
    ready = [0.05, 0.5, 0.0]
    lw = _lerp_keys([(-1.0, ready), (-0.6, out), (-0.15, out), (0.2, [0.1, 0.35, 0.1]), (1.0, ready)], tr)
    lean = _k([(-1.0, 0), (-0.2, 0), (0.0, p["lean_back"]), (0.4, p["lean_back"]), (1.0, 0)], tr)
    hop = p["hop"] * max(0.0, 1 - abs(tr + 0.9) / 0.08)
    return dict(yaw_sh=yaw_sh, yaw_hip=yaw_hip, knee_flex=knee, rw_rel=rw, lw_rel=lw, lean_back=lean, lift=hop)


def serve(tr, p):
    low_start = -0.5 - p["pause"]
    knee = _k([(-1.6, 3), (max(low_start, -1.45), p["knee"]), (-0.5, p["knee"]), (-0.1, p["knee_at_contact"]),
               (0.8, 3)], tr)
    lift = _k([(-1.6, 0), (-0.2, 0), (0.0, p["hop"]), (0.25, 0), (0.8, 0)], tr)
    drop = [min(-0.15, p["contact"][0] - 0.2), -0.05, 0.3]  # racket drop behind the back, hand near shoulder height
    rw = _lerp_keys([(-1.6, [0.1, 0.45, 0.2]), (-0.6, [-0.1, -0.35, 0.3]), (-0.25, drop),
                     (0.0, p["contact"], "accel"), (0.4, [0.4, 0.5, -0.2], "decel"), (0.8, [0.1, 0.45, 0.2])], tr)
    td = p["toss_drop"]
    lw = _lerp_keys([(-1.6, [0.1, 0.45, -0.2]), (min(-0.8, td - 0.3), p["toss_up"]), (td, p["toss_up"]),
                     (td + 0.3, [0.05, 0.4, -0.25]), (0.8, [0.1, 0.45, -0.2])], tr)
    yaw = _k([(-1.6, -50), (-0.5, -50 - p["turn"]), (0.0, -50 + 0.3 * p["turn"]), (0.4, -40), (0.8, -50)], tr)
    tilt = _k([(-1.6, 0), (-0.6, p["tilt"]), (-0.2, p["tilt"]), (0.1, 0), (0.8, 0)], tr)
    x_off = _k([(-1.6, 0), (0.0, 0), (0.6, p["landing"]), (0.75, p["landing"]), (0.8, 0)], tr)
    return dict(yaw_sh=yaw, yaw_hip=yaw * 0.6, knee_flex=knee, rw_rel=rw, lw_rel=lw, lw_from_shoulder=False,
                lift=lift, tilt=tilt, x_off=x_off, elbow_up=True)


def _ramp(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def make_track(kind="forehand", good=True, faults=None, n_strokes=8, gap=None, fps=60.0, noise=0.0,
               img_noise=0.0, seed=0, view="side"):
    """noise: world-landmark jitter (m, iid); img_noise: 2D detection jitter (m-equivalent)."""
    rng = np.random.default_rng(seed)
    p = params(kind, faults, good)
    gap = gap or (3.0 if kind == "serve" else 2.0)
    t = np.arange(0, gap * (n_strokes + 1), 1 / fps)
    contacts = [gap * (k + 1) for k in range(n_strokes)]
    world = np.zeros((len(t), 33, 3))
    for i, ti in enumerate(t):
        c = min(contacts, key=lambda x: abs(x - ti))
        tr = float(np.clip(ti - c, -1.6, 0.8) if kind == "serve" else np.clip(ti - c, -1.0, 1.0))
        if kind == "serve":
            kw = serve(tr, p)
        else:
            kw = forehand(tr, p)
            if kind.startswith("backhand"):
                kw["rw_rel"] = kw["rw_rel"] * np.array([1, 1, -1])
                kw["yaw_sh"], kw["yaw_hip"] = -kw["yaw_sh"], -kw["yaw_hip"]
                if kind == "backhand":  # two-handed
                    kw["lw_rel"] = kw["rw_rel"] + np.array([0.0, 0.03, 0.04])
                    kw["lw_from_shoulder"] = False
            # lateral movement: approach steps before each shot, recovery after (alternating sides)
            z = 0.0
            for k, ck in enumerate(contacts):
                sgn = 1 if k % 2 == 0 else -1
                z += sgn * p["approach"] * _ramp((ti - (ck - 1.0)) / 0.5)
                z -= sgn * p["recovery"] * _ramp((ti - (ck + 0.2)) / 0.6)
            kw["z_off"] = z
        world[i] = _pose_frame(**kw)
    clean = world.copy()
    if noise:
        world = world + rng.normal(0, noise, world.shape)
    if view == "side":
        img = np.stack([CX + PPM * clean[:, :, 0], CY + PPM * clean[:, :, 1]], axis=-1)
    else:  # camera behind the player: image x = player's right
        img = np.stack([CX + PPM * clean[:, :, 2], CY + PPM * clean[:, :, 1]], axis=-1)
    if img_noise:
        img = img + rng.normal(0, img_noise * PPM, img.shape)
    vis = np.ones((len(t), 33))
    return PoseTrack(img=img, world=world, vis=vis, t=t, frame_idx=np.arange(len(t)), fps=fps,
                     width=1200, height=900, video_path=""), contacts


def realistic_noise(track: PoseTrack, z: float, xy: float, img: float, seed: int = 0) -> PoseTrack:
    """Temporally correlated jitter: MediaPipe's 3D guess is weakest in depth (z); 2D detections are tighter."""
    rng = np.random.default_rng(seed)

    def corr(shape, scale):
        n = rng.normal(0, 1, shape)
        k = np.ones(5) / 5
        flat = n.reshape(len(n), -1)
        for c in range(flat.shape[1]):
            flat[:, c] = np.convolve(flat[:, c], k, mode="same") * np.sqrt(5)
        return flat.reshape(shape) * scale

    track.world = track.world + corr(track.world.shape, np.array([xy, xy, z]))
    track.img = track.img + corr(track.img.shape, img * PPM)
    return track
