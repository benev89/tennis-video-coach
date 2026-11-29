import json
import wave
from pathlib import Path

import numpy as np
import pytest

from tvc.body import Body
from tvc.compare import compare
from tvc.metrics import analyse_strokes
from tvc.report import write_report, write_summary
from tvc.rules import evaluate, load_rulebook
from tvc.segment import StrokeEvent, find_strokes, load_audio, onset_strength

from .synth import make_back_view_track, make_track

ROOT = Path(__file__).resolve().parent.parent
BOOK = load_rulebook(ROOT / "evidence" / "faults.yaml")

GS_FAULTS = {"gs_no_unit_turn", "gs_no_hip_rotation", "gs_late_contact", "gs_legs_static",
             "fh_free_arm_passive", "gs_blocked_follow_through"}
SERVE_FAULTS = {"serve_no_leg_drive", "serve_bent_arm_contact", "serve_toss_arm_passive"}


def run(track, contacts=None, view="side", context="drill"):
    """contacts: true contact times; if given, simulate clean ball-sound contact timing."""
    body = Body(track)
    events = find_strokes(body)
    if contacts is not None:
        events = [StrokeEvent(min(contacts, key=lambda c: abs(c - e.t_contact)), e.peak_speed, "audio")
                  for e in events]
    rows = analyse_strokes(body, events, view)
    return rows, evaluate(rows, BOOK, view, context)


@pytest.mark.parametrize("kind", ["forehand", "backhand", "serve"])
def test_strokes_found_and_classified(kind):
    track, contacts = make_track(kind, good=True)
    rows, _ = run(track)
    assert len(rows) == len(contacts)
    assert {r["type"] for r in rows} == {kind}
    for r, c in zip(rows, contacts):
        assert abs(r["t_contact"] - c) < 0.08


def test_good_forehand_has_no_faults():
    rows, ev = run(*make_track("forehand", good=True), view="side")
    assert ev["findings"] == [], [f["id"] for f in ev["findings"]]
    assert {p["id"] for p in ev["passed"]} >= GS_FAULTS


def test_bad_forehand_flags_all_big_faults():
    rows, ev = run(*make_track("forehand", good=False))
    found = {f["id"] for f in ev["findings"]}
    assert found == GS_FAULTS


def test_good_and_bad_serve():
    _, ev_good = run(make_track("serve", good=True)[0])
    assert ev_good["findings"] == [], [f["id"] for f in ev_good["findings"]]
    _, ev_bad = run(make_track("serve", good=False)[0])
    assert {f["id"] for f in ev_bad["findings"]} == SERVE_FAULTS
    assert ev_bad["priority"] == "serve_no_leg_drive"  # grade A comes first


def test_backhand_two_handed_ok():
    rows, ev = run(make_track("backhand", good=True)[0])
    assert all(r["type"] == "backhand" for r in rows)
    assert not {f["id"] for f in ev["findings"]} & GS_FAULTS


def test_footwork_only_in_back_view_rally():
    _, ev_side = run(make_track("forehand", good=True)[0], view="side", context="rally")
    skipped = {s["id"] for s in ev_side["skipped"]}
    assert {"fw_no_split_step", "fw_feet_planted"} <= skipped

    _, ev_drill = run(make_back_view_track(good=True)[0], view="back", context="drill")
    assert "fw_no_split_step" in {s["id"] for s in ev_drill["skipped"]}

    _, ev_good = run(make_back_view_track(good=True)[0], view="back", context="rally")
    assert not {"fw_no_split_step", "fw_feet_planted"} & {f["id"] for f in ev_good["findings"]}
    _, ev_bad = run(make_back_view_track(good=False)[0], view="back", context="rally")
    assert {"fw_no_split_step", "fw_feet_planted"} <= {f["id"] for f in ev_bad["findings"]}
    # contact point needs a side view
    assert "gs_late_contact" in {s["id"] for s in ev_bad["skipped"]}


def test_late_contact_needs_ball_sound():
    _, ev = run(make_track("forehand", good=False)[0])  # no audio contacts
    skipped = {s["id"]: s["reason"] for s in ev["skipped"]}
    assert "ball sound" in skipped["gs_late_contact"]


def test_one_bad_stroke_is_not_a_pattern():
    """Faults need >= 60% of strokes; mix 6 good + 2 bad forehands."""
    good, c1 = make_track("forehand", good=True, n_strokes=6)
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


def test_noise_robustness():
    """Heavier landmark jitter (~1.5 cm) must not create faults on good technique."""
    for seed in range(3):
        _, ev = run(make_track("forehand", good=True, noise=0.015, seed=seed)[0])
        assert ev["findings"] == [], (seed, [f["id"] for f in ev["findings"]])


def test_report_and_compare(tmp_path):
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    for out, good in ((out_a, True), (out_b, False)):
        out.mkdir()
        rows, ev = run(make_track("forehand", good=good)[0])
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
    loaded = load_audio(path)
    onset, hop = onset_strength(loaded)
    peaks = sorted(np.argsort(onset)[-2:] * hop)
    assert abs(peaks[0] - 1.0) < 0.01 and abs(peaks[1] - 2.2) < 0.01


def test_rule_skips_with_too_few_strokes():
    rows, ev = run(make_track("serve", good=False, n_strokes=3)[0])
    assert ev["findings"] == []
    assert any("measurable strokes" in s["reason"] for s in ev["skipped"])


def _realistic_noise(kind, good, z, xy, seed):
    """Temporally correlated jitter, larger in depth (z) as MediaPipe's 3D guess is weakest there."""
    from .synth import CX, CY, PPM

    tr, c = make_track(kind, good=good, noise=0.0, seed=seed)
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, tr.world.shape)
    k = np.ones(5) / 5
    for j in range(33):
        for d in range(3):
            n[:, j, d] = np.convolve(n[:, j, d], k, mode="same") * np.sqrt(5)
    n *= np.array([xy, xy, z])
    tr.world = tr.world + n
    tr.img = np.stack([CX + PPM * tr.world[:, :, 0], CY + PPM * tr.world[:, :, 1]], -1)
    return tr, c


@pytest.mark.parametrize("kind", ["forehand", "backhand", "serve"])
@pytest.mark.parametrize("z,xy", [(0.03, 0.01), (0.06, 0.02)])
def test_no_false_alarms_under_realistic_noise(kind, z, xy):
    for seed in range(3):
        rows, ev = run(*_realistic_noise(kind, True, z, xy, seed))
        assert len(rows) == 8
        assert ev["findings"] == [], (kind, seed, [f["id"] for f in ev["findings"]])


@pytest.mark.parametrize("kind,expected", [("forehand", GS_FAULTS), ("backhand", GS_FAULTS - {"fh_free_arm_passive"}),
                                           ("serve", SERVE_FAULTS)])
def test_big_faults_survive_moderate_noise(kind, expected):
    for seed in range(3):
        _, ev = run(*_realistic_noise(kind, False, 0.03, 0.01, seed))
        assert {f["id"] for f in ev["findings"]} == expected, seed
