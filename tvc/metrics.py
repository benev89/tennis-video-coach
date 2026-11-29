"""Per-stroke classification and measurements.

Only measurements that can show *big* differences from a phone video are
computed. All distances are in torso lengths, angles in degrees.
"""

from __future__ import annotations

import math

import numpy as np

from . import pose as P
from .body import Body
from .segment import StrokeEvent
from .signals import angle_at, nanmax, robust_max, robust_range, smooth, yaw_deg

CORE_JOINTS = [P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE]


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
    return "forehand"


def _hit_direction(body: Body, t_c: float) -> float:
    idx = body.window(t_c - 0.06, t_c + 0.02)
    if len(idx) < 2:
        return 1.0
    x = body.img[idx, body.dom.wrist, 0]
    dx = np.nanmean(np.diff(x))
    return 1.0 if not math.isfinite(dx) or dx >= 0 else -1.0


def _slow(body: Body, x: np.ndarray, seconds: float = 0.12) -> np.ndarray:
    """Extra smoothing for slow body segments (legs, trunk) to suppress landmark jitter."""
    return smooth(x, max(1, int(round(seconds * body.fps)) | 1))


def _knee_flex(body: Body, idx: np.ndarray, side) -> np.ndarray:
    w = body.world
    return _slow(body, 180.0 - angle_at(w[idx, side.hip], w[idx, side.knee], w[idx, side.ankle]))


def _turn(body: Body, idx: np.ndarray, left: int, right: int) -> float:
    return robust_range(_slow(body, yaw_deg(body.world[idx, left], body.world[idx, right])))


def _path_length(points: np.ndarray) -> float:
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return float(np.nansum(d))


def _footwork(body: Body, t_c: float) -> dict:
    idx = body.window(t_c - 1.8, t_c - 0.3)
    out = {"feet_travel": float("nan"), "split_step_hop": float("nan")}
    if len(idx) < 5:
        return out
    s = float(np.nanmedian(body.torso[idx]))
    ank = (body.img[idx, P.L_ANKLE] + body.img[idx, P.R_ANKLE]) / 2
    out["feet_travel"] = _path_length(ank) / s
    hop_idx = body.window(t_c - 1.6, t_c - 0.25)
    if len(hop_idx) >= 5:
        lower_foot_y = np.fmax(body.img[hop_idx, P.L_ANKLE, 1], body.img[hop_idx, P.R_ANKLE, 1])
        ground = np.nanpercentile(lower_foot_y, 90)
        out["split_step_hop"] = float(np.nanmax(ground - lower_foot_y) / s)
    return out


def groundstroke_metrics(body: Body, ev: StrokeEvent, stroke: str) -> dict:
    t_c = ev.t_contact
    i_c = body.index_at(t_c)
    s = body.scale_at(i_c)
    prep = body.window(t_c - 1.0, t_c)
    follow = body.window(t_c, t_c + 0.5)
    w = body.world
    m: dict = {}

    m["shoulder_turn_deg"] = _turn(body, prep, P.L_SHOULDER, P.R_SHOULDER)
    m["hip_turn_deg"] = _turn(body, prep, P.L_HIP, P.R_HIP)
    flex = np.fmax(_knee_flex(body, prep, body.dom), _knee_flex(body, prep, body.non))
    m["knee_flex_max_deg"] = robust_max(flex)

    hit_dir = _hit_direction(body, t_c)
    wx = body.img[i_c, body.dom.wrist, 0]
    m["contact_forward"] = float(hit_dir * (wx - body.hip_mid[i_c, 0]) / s)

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
        m["free_arm_extension"] = nanmax(np.where(raised, ratio, 0.0)) if len(arm_idx) else float("nan")

    if len(follow):
        fy = body.img[follow, body.dom.wrist, 1]
        m["finish_height"] = nanmax((body.sh_mid[follow, 1] - fy) / body.torso[follow])
        travel_idx = body.window(t_c, t_c + 0.4)
        m["post_contact_travel"] = _path_length(body.img[travel_idx, body.dom.wrist]) / s
        peak = nanmax(body.wrist_speed[body.window(t_c - 0.1, t_c + 0.03)])
        after = body.wrist_speed[body.index_at(t_c + 0.08)]
        m["speed_kept_after_contact"] = float(after / peak) if peak and math.isfinite(peak) else float("nan")

    m["wrist_speed_peak"] = ev.peak_speed
    m.update(_footwork(body, t_c))
    return m


def serve_metrics(body: Body, ev: StrokeEvent, view: str) -> dict:
    t_c = ev.t_contact if ev.contact_source == "audio" else serve_contact_time(body, ev.t_contact)
    i_c = body.index_at(t_c)
    s = body.scale_at(i_c)
    load = body.window(t_c - 1.6, t_c - 0.1)
    w = body.world
    m: dict = {}

    front_flex = _knee_flex(body, load, body.non)
    back_flex = _knee_flex(body, load, body.dom)
    m["front_knee_flex_max_deg"] = robust_max(front_flex)
    m["knee_flex_max_deg"] = robust_max(np.fmax(front_flex, back_flex))

    around = body.window(t_c - 0.04, t_c + 0.04)
    elbow = angle_at(w[around, body.dom.shoulder], w[around, body.dom.elbow], w[around, body.dom.wrist])
    m["elbow_at_contact_deg"] = nanmax(elbow)
    m["contact_height"] = float((body.sh_mid[i_c, 1] - body.img[i_c, body.dom.wrist, 1]) / s)

    toss_y = body.img[load, body.non.wrist, 1]
    m["toss_arm_reach"] = nanmax((body.sh_mid[load, 1] - toss_y) / body.torso[load])
    # when did the tossing hand come back below shoulder height before contact?
    above = (body.sh_mid[load, 1] - toss_y) > 0
    if above.any():
        last_above = load[np.where(above)[0][-1]]
        m["toss_arm_drop_before_contact_s"] = float(t_c - body.t[last_above])
    else:
        m["toss_arm_drop_before_contact_s"] = float("nan")

    if len(load) and not np.all(np.isnan(front_flex)):
        k = load[int(np.nanargmax(np.fmax(front_flex, back_flex)))]
        rise_idx = body.window(body.t[k], t_c + 0.1)
        hip_y = body.hip_mid[rise_idx, 1]
        m["leg_drive_hip_rise"] = float((body.hip_mid[k, 1] - np.nanmin(hip_y)) / s) if len(rise_idx) else float("nan")
        if view == "back":
            d = body.img[k, body.dom.shoulder] - body.img[k, body.non.shoulder]
            m["shoulder_tilt_at_loading_deg"] = float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]) + 1e-9)))
    m["shoulder_turn_deg"] = _turn(body, load, P.L_SHOULDER, P.R_SHOULDER)
    m["wrist_speed_peak"] = ev.peak_speed
    return m


def analyse_strokes(body: Body, events: list[StrokeEvent], view: str, force_stroke: str = "auto") -> list[dict]:
    rows = []
    joints = CORE_JOINTS + [body.dom.wrist, body.dom.elbow, body.non.wrist]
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
            row.update(serve_metrics(body, ev, view))
        elif stroke in ("forehand", "backhand"):
            row.update(groundstroke_metrics(body, ev, stroke))
        rows.append({k: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else v) for k, v in row.items()})
    return rows
