"""Find individual strokes in a continuous clip.

1. Every fast peak of the hitting wrist is a stroke candidate.
2. If the clip has usable sound, the moment of contact is refined to the sharp
   "pop" of ball on strings closest to that peak. This is free and usually more
   precise than the wrist peak alone.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .body import Body


@dataclass
class StrokeEvent:
    t_contact: float
    peak_speed: float  # torso lengths per second
    contact_source: str  # "audio" or "wrist-peak"
    t_opponent: float | None = None  # opponent's hit before this stroke (rally clips, from sound)


def find_strokes(body: Body, min_gap_s: float = 0.9, min_speed: float = 5.0) -> list[StrokeEvent]:
    s = np.nan_to_num(body.wrist_speed, nan=0.0)
    if len(s) < 3:
        return []
    cand = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    cand = cand[s[cand] >= min_speed]
    if len(cand) == 0:
        return []
    thresh = max(min_speed, 0.4 * float(np.percentile(s[cand], 90)))
    cand = cand[s[cand] >= thresh]
    chosen: list[int] = []
    gap = max(1, int(round(min_gap_s * body.fps)))
    for i in sorted(cand, key=lambda k: -s[k]):
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(int(i))
    chosen.sort()
    # heavy smoothing shifts peaks; re-locate each one on the raw speed (+-60 ms)
    raw = np.nan_to_num(body.wrist_speed_raw, nan=0.0)
    half = max(1, int(round(0.06 * body.fps)))
    refined = []
    for i in chosen:
        lo, hi = max(0, i - half), min(len(raw), i + half + 1)
        j = lo + int(np.argmax(raw[lo:hi]))
        refined.append(j)
    return [StrokeEvent(float(body.t[j]), float(s[i]), "wrist-peak") for i, j in zip(chosen, refined)]


def load_audio(video: Path, rate: int = 16000) -> np.ndarray | None:
    from .pose import ffmpeg_exe

    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1",
           "-ar", str(rate), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if len(raw) < rate // 2:
        return None
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def onset_strength(audio: np.ndarray, rate: int = 16000) -> tuple[np.ndarray, float]:
    """1 ms resolution onset curve; returns (curve, hop_seconds)."""
    hp = np.diff(audio, prepend=audio[:1])  # crude high-pass: impacts are broadband
    hop = rate // 1000
    n = len(hp) // hop
    env = np.abs(hp[: n * hop]).reshape(n, hop).max(axis=1)
    base_w = 50
    kernel = np.ones(base_w) / base_w
    baseline = np.convolve(env, kernel, mode="same")
    return np.maximum(env - baseline, 0.0), hop / rate


def refine_with_audio(events: list[StrokeEvent], video: Path, slowmo_factor: float = 1.0,
                      before: float = 0.15, after: float = 0.10) -> tuple[list[StrokeEvent], bool]:
    """Snap each contact to the nearest sharp impact sound. Returns (events, audio_used)."""
    if slowmo_factor != 1.0 or not events:
        return events, False
    audio = load_audio(video)
    if audio is None:
        return events, False
    onset, hop_s = onset_strength(audio)
    noise = float(np.median(onset)) + 1e-6
    mad = float(np.median(np.abs(onset - np.median(onset)))) + 1e-6
    out = []
    used = 0
    prev_t = None
    for ev in events:
        i0 = max(0, int((ev.t_contact - before) / hop_s))
        i1 = min(len(onset), int((ev.t_contact + after) / hop_s))
        if i1 - i0 < 3:
            out.append(ev)
            continue
        seg = onset[i0:i1]
        k = int(np.argmax(seg))
        if seg[k] > noise + 12 * mad:
            new = StrokeEvent((i0 + k) * hop_s, ev.peak_speed, "audio")
            used += 1
        else:
            new = StrokeEvent(ev.t_contact, ev.peak_speed, ev.contact_source)
        new.t_opponent = _opponent_hit(onset, hop_s, new.t_contact, prev_t, noise, mad)
        prev_t = new.t_contact
        out.append(new)
    return out, used > 0


def _opponent_hit(onset: np.ndarray, hop_s: float, t_c: float, prev_t: float | None,
                  noise: float, mad: float) -> float | None:
    """Strongest impact sound between my previous shot and this one = opponent's hit.

    Only meaningful in rallies. Quieter than my own hit (further away), hence a lower bar.
    """
    t0 = (prev_t + 0.4) if prev_t is not None else t_c - 2.5
    t1 = t_c - 0.35
    i0, i1 = max(0, int(t0 / hop_s)), min(len(onset), int(t1 / hop_s))
    if i1 - i0 < 3:
        return None
    seg = onset[i0:i1]
    k = int(np.argmax(seg))
    return (i0 + k) * hop_s if seg[k] > noise + 6 * mad else None
