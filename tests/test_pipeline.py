import json
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tvc.body import Body
from tvc.compare import compare
from tvc.metrics import analyse_strokes
from tvc.pose import _pick_player
from tvc.report import write_report, write_summary
from tvc.rules import evaluate, load_rulebook
from tvc.segment import StrokeEvent, find_strokes, load_audio, onset_strength

from .synth import GS_FAULTS, SERVE_FAULTS, make_track, realistic_noise

ROOT = Path(__file__).resolve().parent.parent
BOOK = load_rulebook(ROOT / "evidence" / "faults.yaml")
RULES = {r["id"]: r for r in BOOK["faults"]}

# faults that physically drag another one along (also in real life)
IMPLIED = {
    "gs_no_unit_turn": {"gs_no_hip_rotation"},           # synthetic arm-only swing turns hips little too
    "gs_falling_back": {"gs_late_contact"},              # leaning back pulls the contact point back
    "serve_contact_behind": {"serve_bent_arm_contact"},  # reaching back for the ball bends the arm
}


def run(track, contacts=None, view="side", context="drill"):
    """contacts: true contact times; if given, simulate clean ball-sound contact timing."""
    body = Body(track, view=view)
    events = find_strokes(body)
    if contacts is not None:
        events = [StrokeEvent(min(contacts, key=lambda c: abs(c - e.t_contact)), e.peak_speed, "audio")
                  for e in events]
    rows = analyse_strokes(body, events)
    return rows, evaluate(rows, BOOK, view, context)


def fired(ev, experimental=True):
    out = {f["id"] for f in ev["findings"]}
    if experimental:
        out |= {x["id"] for x in ev["experimental"] if x["fired"]}
    return out


def visible(rule_id, view, context="rally"):
    r = RULES[rule_id]
    return view in r.get("views", ["side", "back"]) and context in r.get("contexts", [context])


# ------------------------------------------------------------------ detection
@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("kind,expected", [("forehand", "forehand"), ("backhand", "backhand"),
                                           ("backhand1h", "backhand"), ("serve", "serve")])
def test_strokes_found_and_classified(kind, expected, view):
    track, contacts = make_track(kind, view=view)
    rows, _ = run(track, view=view)
    assert len(rows) == len(contacts)
    assert {r["type"] for r in rows} == {expected}
    for r, c in zip(rows, contacts):
        assert abs(r["t_contact"] - c) < 0.08


@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("kind", ["forehand", "backhand", "serve"])
def test_good_technique_raises_nothing(kind, view):
    rows, ev = run(*make_track(kind, view=view), view=view, context="rally")
    assert fired(ev) == set(), (kind, view, fired(ev))


@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("fault", sorted(SERVE_FAULTS))
def test_single_serve_fault(fault, view):
    _, ev = run(*make_track("serve", faults={fault}, view=view), view=view)
    expected = {f for f in {fault} | IMPLIED.get(fault, set()) if visible(f, view)}
    assert fired(ev) == expected


@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("fault", sorted(GS_FAULTS))
def test_single_groundstroke_fault(fault, view):
    _, ev = run(*make_track("forehand", faults={fault}, view=view), view=view, context="rally")
    expected = {f for f in {fault} | IMPLIED.get(fault, set()) if visible(f, view)}
    assert fired(ev) == expected
    if not visible(fault, view):
        assert fault in {s["id"] for s in ev["skipped"]}  # reported as "not checked", never guessed


def test_footwork_needs_rally_context():
    _, ev = run(*make_track("forehand", faults={"fw_no_split_step"}, view="back"), view="back", context="drill")
    assert "fw_no_split_step" in {s["id"] for s in ev["skipped"]}


def test_late_contact_needs_ball_sound():
    _, ev = run(make_track("forehand", good=False)[0])  # no audio contacts
    skipped = {s["id"]: s["reason"] for s in ev["skipped"]}
    assert "ball sound" in skipped["gs_late_contact"]


def test_one_bad_stroke_is_not_a_pattern():
    """Faults need >= 60% of strokes; mix 6 good + 2 bad forehands."""
    good, _ = make_track("forehand", good=True, n_strokes=6)
    bad, _ = make_track("forehand", good=False, n_strokes=2, seed=1)
    bad.t = bad.t + good.t[-1] + 1 / good.fps
    merged = type(good)(
        img=np.concatenate([good.img, bad.img]), world=np.concatenate([good.world, bad.world]),
        vis=np.concatenate([good.vis, bad.vis]), t=np.concatenate([good.t, bad.t]),
        frame_idx=np.arange(len(good.t) + len(bad.t)), fps=good.fps, width=good.width,
        height=good.height, video_path="")
    rows, ev = run(merged)
    assert len(rows) == 8
    assert ev["findings"] == []


def test_rule_skips_with_too_few_strokes():
    rows, ev = run(make_track("serve", good=False, n_strokes=3)[0])
    assert ev["findings"] == []
    assert any("measurable strokes" in s["reason"] for s in ev["skipped"])


def test_experimental_never_priority():
    _, ev = run(*make_track("forehand", faults={"gs_sequence_reversed"}))
    assert ev["findings"] == [] and ev["priority"] is None
    assert any(x["fired"] for x in ev["experimental"])


# ------------------------------------------------------------------ noise
NOISE = {"moderate": (0.03, 0.01, 0.004), "heavy": (0.06, 0.02, 0.008)}  # z, xy (3D), image (m)


@pytest.mark.parametrize("level", ["moderate", "heavy"])
@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("kind", ["forehand", "backhand", "serve"])
def test_no_false_alarms_under_noise(kind, view, level):
    for seed in range(3):
        track, c = make_track(kind, view=view)
        rows, ev = run(realistic_noise(track, *NOISE[level], seed=seed), c, view=view, context="rally")
        assert len(rows) == 8
        assert fired(ev, experimental=False) == set(), (kind, view, seed, fired(ev))


@pytest.mark.parametrize("view", ["side", "back"])
@pytest.mark.parametrize("kind", ["forehand", "serve"])
def test_big_faults_survive_moderate_noise(kind, view):
    table = SERVE_FAULTS if kind == "serve" else GS_FAULTS
    for fault in table:
        if RULES[fault].get("experimental") or not visible(fault, view):
            continue
        track, c = make_track(kind, faults={fault}, view=view)
        _, ev = run(realistic_noise(track, *NOISE["moderate"], seed=1), c, view=view, context="rally")
        assert fault in fired(ev, experimental=False), (fault, view)


# ------------------------------------------------------------------ other parts
def test_pick_player_prefers_the_near_player_and_stays_with_them():
    def person(cx, cy, size):
        lm = [SimpleNamespace(x=cx, y=cy) for _ in range(33)]
        for i in (11, 12):
            lm[i] = SimpleNamespace(x=cx, y=cy - size)
        return lm

    near, far = person(0.5, 0.8, 0.15), person(0.5, 0.3, 0.04)
    assert _pick_player([far, near], 100, 100, None) == 1
    a, b = person(0.3, 0.7, 0.15), person(0.7, 0.7, 0.16)  # similar size: stay with the previous one
    assert _pick_player([a, b], 100, 100, np.array([30.0, 70.0])) == 0


def test_report_and_compare(tmp_path):
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    for out, good in ((out_a, True), (out_b, False)):
        out.mkdir()
        rows, ev = run(*make_track("forehand", good=good))
        settings = {"date": "2026-11-29", "video": "x.mov", "view": "side", "context": "drill", "hand": "right"}
        quality = {"tracked_share": 1.0, "fps": 60, "audio_used": False, "audio_contacts": 0, "excluded": 0}
        write_summary(out, out.name, settings, rows, ev, BOOK, quality)
        report = write_report(out, out.name, settings, rows, ev, BOOK, quality, {}).read_text(encoding="utf-8")
        assert "For my AI coach" in report
    assert "No big faults found" in (out_a / "report.md").read_text(encoding="utf-8")
    assert "Priority:" in (out_b / "report.md").read_text(encoding="utf-8")
    json.loads((out_b / "summary.json").read_text(encoding="utf-8"))
    md = compare(out_a, out_b, tmp_path / "compare.md").read_text(encoding="utf-8")
    assert "**yes**" in md


def test_export_contains_no_video(tmp_path):
    from tvc.cli import main

    out = tmp_path / "analysis"
    out.mkdir()
    rows, ev = run(*make_track("serve"))
    settings = {"date": "2026-11-29", "video": "x.mov", "view": "side", "context": "drill", "hand": "right"}
    quality = {"tracked_share": 1.0, "fps": 60, "audio_used": False, "audio_contacts": 0, "excluded": 0}
    write_summary(out, "s", settings, rows, ev, BOOK, quality)
    make_track("serve")[0].save(out / "landmarks.npz")
    assert main(["export", str(out), "--note", "serves 1-8 normal"]) == 0
    names = set(zipfile.ZipFile(out.with_suffix(".zip")).namelist())
    assert {"summary.json", "landmarks.npz", "NOTE.txt"} <= names
    assert not any(n.lower().endswith((".mp4", ".mov")) for n in names)


def test_audio_contact_detection(tmp_path):
    rate = 16000
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.01, rate * 3).astype(np.float32)
    for t in (1.0, 2.2):
        i = int(t * rate)
        audio[i:i + 40] += np.hanning(40).astype(np.float32) * 0.8 * np.sign(rng.normal(size=40)).astype(np.float32)
    path = tmp_path / "clicks.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    onset, hop = onset_strength(load_audio(path))
    peaks = sorted(np.argsort(onset)[-2:] * hop)
    assert abs(peaks[0] - 1.0) < 0.01 and abs(peaks[1] - 2.2) < 0.01
