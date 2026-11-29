"""Per-stroke classification and measurements.

Only measurements that can show *big* differences from a phone video are
computed. Distances are in torso lengths, angles in degrees, times in seconds.

The serve is measured along its kinetic chain (Kovacs & Ellenbecker's stages):
loading (legs down) -> drive (legs up) -> trunk (tilt, rotation) -> arm (elbow,
contact) -> landing. Groundstrokes: preparation -> legs -> hips -> trunk -> arm
-> contact -> follow-through, plus footwork around the shot in rallies.
"""

from __future__ import annotations

import math

import numpy as np

from . import pose as P
from .body import Body
from .segment import StrokeEvent
from .signals import angle_at, nanmax, robust_max, robust_range, smooth, yaw_deg

CORE_JOINTS = [P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE]
NAN = float("nan")


# ----------------------------------------------------------------- helpers
def _slow(body: Body, x: np.ndarray, seconds: float = 0.12) -> np.ndarray:
    """Extra smoothing for slow body segments (legs, trunk) to suppress landmark jitter."""
    return smooth(x, max(1, int(round(seconds * body.fps)) | 1))


def _knee_flex(body: Body, idx: np.ndarray, side) -> np.ndarray:
    w = body.world
    return _slow(body, 180.0 - angle_at(w[idx, side.hip], w[idx, side.knee], w[idx, side.ankle]))


def _rotation(body: Body, idx: np.ndarray, part: str) -> np.ndarray:
    """Rotation angle series of the shoulder or hip line.

    Side view: MediaPipe's 3D estimate (yaw in the horizontal plane).
    Back view: projected width in the image, which is more reliable from behind.
    """
    if body.view == "back":
        return _slow(body, body.rot2d[part][idx])
    a, b = (P.L_SHOULDER, P.R_SHOULDER) if part == "shoulder" else (P.L_HIP, P.R_HIP)
    return _slow(body, yaw_deg(body.world[idx, a], body.world[idx, b]))


def _turn(body: Body, idx: np.ndarray, part: str) -> float:
    return robust_range(_rotation(body, idx, part)) if len(idx) else NAN


def _compression(body: Body, idx: np.ndarray) -> np.ndarray:
    """How much lower the hips are than when standing tall (0 = tall, 0.1 = 10% lower)."""
    return (body.leg_ref - body.leg_height[idx]) / body.leg_ref


def _path_length(points: np.ndarray) -> float:
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return float(np.nansum(d))


def _wrist_dx(body: Body, t_c: float) -> float:
    idx = body.window(t_c - 0.06, t_c + 0.02)
    if len(idx) < 2:
        return 0.0
    dx = np.nanmean(np.diff(body.img[idx, body.dom.wrist, 0] - body.hip_mid[idx, 0]))
    return float(dx) if math.isfinite(dx) else 0.0


def clip_forward_direction(body: Body, events: list[StrokeEvent]) -> float:
    """Image direction towards the net (+1 / -1). Side view: every shot in a clip goes the same way,
    so a majority vote over all strokes is more robust than deciding stroke by stroke."""
    votes = [np.sign(_wrist_dx(body, ev.t_contact)) for ev in events]
    return 1.0 if sum(votes) >= 0 else -1.0


def _peak_time(body: Body, idx: np.ndarray, series: np.ndarray) -> float:
    v = np.abs(np.gradient(series, body.t[idx])) if len(idx) > 2 else np.array([np.nan])
    if np.isnan(v).all():
        return NAN
    return float(body.t[idx[int(np.nanargmax(v))]])


# ------------------------------------------------------------ classification
def serve_contact_time(body: Body, t_peak: float) -> float:
    """Serve contact ~ highest point of the hitting hand near the speed peak."""
    idx = body.window(t_peak - 0.15, t_peak + 0.1)
    y = body.img[idx, body.dom.wrist, 1]
    if len(idx) == 0 or np.isnan(y).all():
        return t_peak
    return float(body.t[idx[int(np.nanargmin(y))]])


def classify(body: Body, t_c: float) -> str:
    i = body.index_at(serve_contact_time(body, t_c))
    s = body.scale_at(i)
    w = body.img[i, body.dom.wrist]
    nose = body.img[i, P.NOSE]
    sh = body.sh_mid[i]
    if np.isnan(w).any() or np.isnan(sh).any() or not math.isfinite(s):
        return "unknown"
    above_shoulder = (sh[1] - w[1]) / s
    above_nose = (nose[1] - w[1]) / s if not np.isnan(nose).any() else above_shoulder - 0.4
    if above_shoulder > 0.5 and above_nose > 0.05:
        # a high forehand finish can look like this too; a serve also has a toss
        toss = body.window(t_c - 1.2, t_c - 0.1)
        toss_h = (body.sh_mid[toss, 1] - body.img[toss, body.non.wrist, 1]) / body.torso[toss]
        if len(toss) and nanmax(toss_h) > 0.3:
            return "serve"
    idx = body.window(t_c - 0.15, t_c + 0.03)
    d = np.linalg.norm(body.img[idx, body.dom.wrist] - body.img[idx, body.non.wrist], axis=1) / body.torso[idx]
    d = d[~np.isnan(d)]
    if len(d) and np.median(d) < 0.5:
        return "backhand"  # two-handed backhand: both hands on the racket
    # one-handed (e.g. slice) backhand: hitting hand on the non-dominant side of the body
    side = _hand_side(body, body.index_at(t_c))
    if math.isfinite(side) and side < -0.15:
        return "backhand"
    return "forehand"


def _hand_side(body: Body, i: int) -> float:
    """Signed lateral position of the hitting hand: + = hitting-arm side (torso lengths)."""
    if body.view == "back":
        right_is_plus = 1.0 if body.hand == "right" else -1.0
        return float(right_is_plus * (body.img[i, body.dom.wrist, 0] - body.hip_mid[i, 0]) / body.torso[i])
    w = body.world[i]
    axis = w[body.dom.hip] - w[body.non.hip]
    n = np.linalg.norm(axis)
    if not math.isfinite(n) or n < 1e-6:
        return NAN
    torso_w = np.linalg.norm((w[P.L_SHOULDER] + w[P.R_SHOULDER]) / 2 - (w[P.L_HIP] + w[P.R_HIP]) / 2)
    rel = w[body.dom.wrist] - (w[P.L_HIP] + w[P.R_HIP]) / 2
    return float(np.dot(rel, axis / n) / max(torso_w, 1e-6))


# ------------------------------------------------------------- footwork
def _footwork(body: Body, ev: StrokeEvent) -> dict:
    t_c = ev.t_contact
    out = {"feet_travel": NAN, "split_step_hop": NAN, "recovery_travel": NAN, "split_step_vs_opponent_s": NAN}
    # approach steps: after the opponent's hit (if heard), else the last 1.2 s; excludes the previous recovery
    t0 = max(ev.t_opponent - 0.2, t_c - 1.6) if ev.t_opponent is not None else t_c - 1.2
    before = body.window(t0, t_c - 0.2)
    if len(before) >= 5:
        s = float(np.nanmedian(body.torso[before]))
        out["feet_travel"] = _path_length(body.ank_mid[before]) / s
    hop_idx = body.window(t_c - 1.6, t_c - 0.25)
    if len(hop_idx) >= 5:
        s = float(np.nanmedian(body.torso[hop_idx]))
        lower_foot_y = np.fmax(body.img[hop_idx, P.L_ANKLE, 1], body.img[hop_idx, P.R_ANKLE, 1])
        ground = np.nanpercentile(lower_foot_y, 90)
        lift = (ground - lower_foot_y) / s
        out["split_step_hop"] = float(np.nanmax(lift))
        if ev.t_opponent is not None and out["split_step_hop"] >= 0.04:
            # landing = first frame after the highest point of the hop where both feet are down again
            k = int(np.nanargmax(lift))
            down = np.where(lift[k:] < 0.3 * lift[k])[0]
            if len(down):
                out["split_step_vs_opponent_s"] = float(body.t[hop_idx[k + down[0]]] - ev.t_opponent)
    after = body.window(t_c + 0.2, t_c + 1.0)
    if len(after) >= 5:
        s = float(np.nanmedian(body.torso[after]))
        out["recovery_travel"] = _path_length(body.ank_mid[after]) / s
    return out


# ------------------------------------------------------------ groundstrokes
def groundstroke_metrics(body: Body, ev: StrokeEvent, stroke: str, hit_dir: float = 1.0) -> dict:
    t_c = ev.t_contact
    i_c = body.index_at(t_c)
    s = body.scale_at(i_c)
    prep = body.window(t_c - 1.0, t_c)
    follow = body.window(t_c, t_c + 0.5)
    w = body.world
    m: dict = {}

    # preparation and rotation
    m["shoulder_turn_deg"] = _turn(body, prep, "shoulder")
    m["hip_turn_deg"] = _turn(body, prep, "hip")
    swing = body.window(t_c - 0.4, t_c + 0.02)
    if len(swing) > 3:
        t_hip = _peak_time(body, swing, _rotation(body, swing, "hip"))
        t_sh = _peak_time(body, swing, _rotation(body, swing, "shoulder"))
        m["hips_lead_shoulders_s"] = t_sh - t_hip  # + = hips rotate first (proximal to distal)

    # legs
    flex = np.fmax(_knee_flex(body, prep, body.dom), _knee_flex(body, prep, body.non))
    m["knee_flex_max_deg"] = robust_max(flex)
    m["leg_compression"] = robust_max(_compression(body, prep))

    # contact
    if body.view == "side":
        wx = body.img[i_c, body.dom.wrist, 0]
        m["contact_forward"] = float(hit_dir * (wx - body.hip_mid[i_c, 0]) / s)
        lean = body.lean_x[body.window(t_c - 0.05, t_c + 0.05)]
        m["trunk_lean_back_deg"] = float(-hit_dir * np.nanmedian(lean)) if len(lean) else NAN
    else:
        m["contact_spacing"] = abs(_hand_side(body, i_c))

    # free arm
    if stroke == "forehand":
        # extension of the free arm, counted only while the hand is raised above mid-torso
        # (a straight arm hanging down is not "using the free arm")
        arm_idx = body.window(t_c - 1.0, t_c - 0.15)
        reach = np.linalg.norm(w[arm_idx, body.non.wrist] - w[arm_idx, body.non.shoulder], axis=1)
        length = (np.linalg.norm(w[arm_idx, body.non.shoulder] - w[arm_idx, body.non.elbow], axis=1)
                  + np.linalg.norm(w[arm_idx, body.non.elbow] - w[arm_idx, body.non.wrist], axis=1))
        raised = body.img[arm_idx, body.non.wrist, 1] < body.sh_mid[arm_idx, 1] + 0.5 * body.torso[arm_idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = reach / np.nanmedian(length)
        m["free_arm_extension"] = nanmax(np.where(raised, ratio, 0.0)) if len(arm_idx) else NAN

    # follow-through
    if len(follow):
        fy = body.img[follow, body.dom.wrist, 1]
        m["finish_height"] = nanmax((body.sh_mid[follow, 1] - fy) / body.torso[follow])
        travel_idx = body.window(t_c, t_c + 0.4)
        rel = body.img[travel_idx, body.dom.wrist] - body.hip_mid[travel_idx]
        m["post_contact_travel"] = _path_length(rel) / s
        peak = nanmax(body.wrist_speed[body.window(t_c - 0.1, t_c + 0.03)])
        after = body.wrist_speed[body.index_at(t_c + 0.08)]
        m["speed_kept_after_contact"] = float(after / peak) if peak and math.isfinite(peak) else NAN

    m["wrist_speed_peak"] = ev.peak_speed
    m.update(_footwork(body, ev))
    return m


# -------------------------------------------------------------------- serve
def serve_metrics(body: Body, ev: StrokeEvent, hit_dir: float = 1.0) -> dict:
    t_c = ev.t_contact if ev.contact_source == "audio" else serve_contact_time(body, ev.t_contact)
    i_c = body.index_at(t_c)
    s = body.scale_at(i_c)
    load = body.window(t_c - 1.6, t_c - 0.1)
    w = body.world
    m: dict = {}
    if len(load) < 5:
        return m

    # 1. loading: legs go down
    front_flex = _knee_flex(body, load, body.non)
    back_flex = _knee_flex(body, load, body.dom)
    m["front_knee_flex_max_deg"] = robust_max(front_flex)
    m["knee_flex_max_deg"] = robust_max(np.fmax(front_flex, back_flex))
    comp = _compression(body, load)
    m["leg_compression"] = robust_max(comp)
    k_low = int(np.nanargmax(comp)) if not np.isnan(comp).all() else 0
    i_low = load[k_low]
    t_low = float(body.t[i_low])

    # 2. rhythm: how long the player stays at the bottom (long pause wastes the stretch-shortening effect)
    cmax = comp[k_low]
    if math.isfinite(cmax) and cmax >= 0.04:
        deep = comp >= 0.85 * cmax
        a = b = k_low
        while a > 0 and deep[a - 1]:
            a -= 1
        while b < len(deep) - 1 and deep[b + 1]:
            b += 1
        m["loading_pause_s"] = float(body.t[load[b]] - body.t[load[a]])
    else:
        m["loading_pause_s"] = NAN

    # 3. drive: legs push up into the ball
    rise_idx = body.window(t_low, t_c + 0.15)
    if len(rise_idx):
        m["leg_drive_hip_rise"] = float((body.hip_mid[i_low, 1] - np.nanmin(body.hip_mid[rise_idx, 1])) / s)
    m["legs_to_contact_s"] = float(t_c - t_low)

    # 4. trunk: tilt (back view) and rotation
    if body.view == "back":
        tilt_idx = body.window(t_c - 0.9, t_c - 0.1)
        d = body.img[tilt_idx, body.dom.shoulder] - body.img[tilt_idx, body.non.shoulder]
        tilt = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0]) + 1e-9))
        m["shoulder_tilt_max_deg"] = robust_max(_slow(body, tilt))
    m["shoulder_turn_deg"] = _turn(body, load, "shoulder")

    # 5. tossing arm
    toss_y = body.img[load, body.non.wrist, 1]
    m["toss_arm_reach"] = nanmax((body.sh_mid[load, 1] - toss_y) / body.torso[load])
    above = (body.sh_mid[load, 1] - toss_y) > 0
    if above.any():
        m["toss_arm_drop_before_contact_s"] = float(t_c - body.t[load[np.where(above)[0][-1]]])

    # 6. hitting arm: elbow height in the racket drop (experimental), extension at contact
    drop = body.window(t_c - 0.4, t_c - 0.05)
    ys = body.img[drop, body.dom.wrist, 1]
    if len(drop) and not np.isnan(ys).all():
        k = drop[int(np.nanargmax(ys))]
        m["elbow_abduction_deg"] = float(angle_at(w[k, body.dom.elbow], w[k, body.dom.shoulder], w[k, body.dom.hip]))
    around = body.window(t_c - 0.04, t_c + 0.04)
    elbow = angle_at(w[around, body.dom.shoulder], w[around, body.dom.elbow], w[around, body.dom.wrist])
    m["elbow_at_contact_deg"] = nanmax(elbow)
    m["contact_height"] = float((body.sh_mid[i_c, 1] - body.img[i_c, body.dom.wrist, 1]) / s)

    # 7. contact position and landing (side view: forward = into the court)
    if body.view == "side":
        m["contact_forward"] = float(hit_dir * (body.img[i_c, body.dom.wrist, 0] - body.hip_mid[i_c, 0]) / s)
        i0, i1 = body.index_at(t_c - 0.8), body.index_at(t_c + 0.6)
        m["landing_forward"] = float(hit_dir * (body.ank_mid[i1, 0] - body.ank_mid[i0, 0]) / s)

    m["wrist_speed_peak"] = ev.peak_speed
    return m


def analyse_strokes(body: Body, events: list[StrokeEvent], force_stroke: str = "auto") -> list[dict]:
    rows = []
    joints = CORE_JOINTS + [body.dom.wrist, body.dom.elbow, body.non.wrist]
    hit_dir = clip_forward_direction(body, events)
    for ev in events:
        stroke = classify(body, ev.t_contact) if force_stroke == "auto" else force_stroke
        quality = body.tracked_fraction(body.window(ev.t_contact - 1.0, ev.t_contact + 0.4), joints)
        row = {
            "stroke_no": len(rows) + 1,
            "type": stroke,
            "t_contact": round(ev.t_contact, 3),
            "contact_source": ev.contact_source,
            "tracking_quality": round(quality, 2),
        }
        if stroke == "serve":
            if ev.contact_source != "audio":
                row["t_contact"] = round(serve_contact_time(body, ev.t_contact), 3)
            row.update(serve_metrics(body, ev, hit_dir))
        elif stroke in ("forehand", "backhand"):
            row.update(groundstroke_metrics(body, ev, stroke, hit_dir))
        rows.append({k: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else v) for k, v in row.items()})
    return rows
