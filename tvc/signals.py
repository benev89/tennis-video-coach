"""Small numeric helpers: gap filling, smoothing, angles, speeds."""

from __future__ import annotations

import numpy as np


def fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN runs of at most `max_gap` samples along axis 0."""
    x = np.array(x, dtype=float, copy=True)
    flat = x.reshape(len(x), -1)
    idx = np.arange(len(x))
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if not bad.any() or bad.all():
            continue
        good = ~bad
        filled = np.interp(idx, idx[good], col[good])
        # only fill short runs that are bounded on both sides
        run_start = None
        for i in range(len(col) + 1):
            is_bad = i < len(col) and bad[i]
            if is_bad and run_start is None:
                run_start = i
            elif not is_bad and run_start is not None:
                run_len = i - run_start
                bounded = run_start > 0 and i < len(col)
                if run_len <= max_gap and bounded:
                    col[run_start:i] = filled[run_start:i]
                run_start = None
        flat[:, c] = col
    return flat.reshape(x.shape)


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along axis 0 that ignores NaNs."""
    if window <= 1:
        return x
    x = np.asarray(x, dtype=float)
    k = np.ones(window)
    flat = x.reshape(len(x), -1)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        valid = ~np.isnan(col)
        num = np.convolve(np.where(valid, col, 0.0), k, mode="same")
        den = np.convolve(valid.astype(float), k, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            res = num / den
        res[~valid] = np.nan
        out[:, c] = res
    return out.reshape(x.shape)


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees for arrays of points (..., D). 180 = straight."""
    v1 = a - b
    v2 = c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(v1 * v2, axis=-1) / n
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def yaw_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Heading of the left->right segment in the horizontal (x-z) plane, unwrapped."""
    d = right - left
    ang = np.degrees(np.arctan2(d[..., 2], d[..., 0]))
    valid = ~np.isnan(ang)
    out = np.full_like(ang, np.nan)
    if valid.any():
        out[valid] = np.degrees(np.unwrap(np.radians(ang[valid])))
    return out


def speed(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Speed magnitude of a (N, D) trajectory (units per second)."""
    v = np.gradient(points, t, axis=0)
    return np.linalg.norm(v, axis=-1)


def nanrange(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.max() - x.min()) if len(x) else float("nan")


def nanmax(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.max()) if len(x) else float("nan")


def nanmin(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(x.min()) if len(x) else float("nan")


def robust_range(x: np.ndarray, lo: float = 5, hi: float = 95) -> float:
    """Percentile range: like max-min, but a few noisy frames cannot inflate it."""
    x = x[~np.isnan(x)]
    return float(np.percentile(x, hi) - np.percentile(x, lo)) if len(x) else float("nan")


def robust_max(x: np.ndarray, q: float = 90) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")
