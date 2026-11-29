"""End-to-end smoke test with the real MediaPipe model, ffmpeg and an iPhone-style HEVC .mov with sound.

Runs only with TVC_SMOKE=1 (in CI on Windows and Linux): it downloads the pose model.
The clip shows a stick figure, which MediaPipe does not see as a person, so the expected
result is "no strokes found" -- the point is that every step up to there works on the platform.
"""

import os
import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("TVC_SMOKE") != "1", reason="set TVC_SMOKE=1 to run")


@pytest.fixture(scope="module")
def iphone_clip(tmp_path_factory):
    import imageio_ffmpeg

    from tvc.visuals import draw_skeleton

    from .synth import make_track

    d = tmp_path_factory.mktemp("clip")
    track, _ = make_track("forehand", n_strokes=2, fps=30)
    raw = d / "raw.mp4"
    w = imageio_ffmpeg.write_frames(str(raw), (track.width, track.height), fps=30, codec="libx264",
                                    pix_fmt_in="rgb24", macro_block_size=2)
    w.send(None)
    for k in range(track.n):
        f = np.full((track.height, track.width, 3), 90, np.uint8)
        draw_skeleton(f, track.img[k])
        w.send(f[:, :, ::-1].copy())
    w.close()
    folder = d / "Session 1"
    folder.mkdir()
    mov = folder / "serve_1st.MOV"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(raw), "-f", "lavfi", "-i", "sine=frequency=1000:duration=6",
           "-c:v", "libx265", "-tag:v", "hvc1", "-c:a", "aac", "-shortest", str(mov)]
    if subprocess.run(cmd, capture_output=True).returncode != 0:  # ffmpeg build without x265: H.264 .MOV
        cmd[cmd.index("libx265")] = "libx264"
        subprocess.run([c for c in cmd if c not in ("-tag:v", "hvc1")], check=True, capture_output=True)
    return mov


def test_check_analyze_session_end_to_end(iphone_clip, tmp_path):
    from tvc.cli import main
    from tvc.segment import load_audio

    common = ["--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache"),
              "--models", str(tmp_path / "models"), "--model", "lite"]
    assert main(["check", str(iphone_clip), *common]) == 0
    assert list((tmp_path / "out").glob("*_pose_check.mp4"))
    assert (tmp_path / "models" / "pose_landmarker_lite.task").stat().st_size > 1_000_000
    audio = load_audio(iphone_clip)
    assert audio is not None and len(audio) > 16000
    assert main(["analyze", str(iphone_clip), *common]) == 2  # no person -> no strokes, but no crash
    assert main(["session", str(iphone_clip.parent), *common]) == 2
    assert list((tmp_path / "out").glob("*_session_Session_1/session.md"))
