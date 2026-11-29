from types import SimpleNamespace

from tvc import pose
from tvc.cli import main
from tvc.session import clip_settings

from .synth import make_track

DEFAULTS = SimpleNamespace(view="back", context="drill", stroke="auto")


def test_clip_settings_from_file_name():
    assert clip_settings("serve_1st.MOV", DEFAULTS) == {"view": "back", "context": "drill", "stroke": "serve",
                                                        "serve_kind": "first"}
    assert clip_settings("2nd serves.mov", DEFAULTS)["serve_kind"] == "second"
    s = clip_settings("rally-side.MP4", DEFAULTS)
    assert (s["view"], s["context"], s["stroke"]) == ("side", "rally", "auto")
    assert clip_settings("IMG_1234.MOV", DEFAULTS) == {"view": "back", "context": "drill", "stroke": "auto",
                                                       "serve_kind": None}
    assert clip_settings("match_fh.mov", DEFAULTS)["stroke"] == "forehand"


def test_session_analyses_all_clips_and_compares_serves(tmp_path, monkeypatch):
    folder = tmp_path / "Training 6 Dec"
    folder.mkdir()
    tracks = {
        "serve_1st": make_track("serve", view="back")[0],
        "serve_2nd": make_track("serve", faults={"serve_no_upward_drive"}, view="back")[0],
        "forehand_basket": make_track("forehand", view="back")[0],
    }
    still = make_track("forehand", view="back")[0]
    still.img[:] = still.img[0]  # nobody moves: no strokes
    still.world[:] = still.world[0]
    tracks["warmup"] = still
    for name in tracks:
        (folder / f"{name}.MOV").write_bytes(b"")
    (folder / "notes.txt").write_text("not a video")

    def fake_extract(video, *a, **k):
        return tracks[video.stem]

    monkeypatch.setattr(pose, "extract_pose", fake_extract)
    out = tmp_path / "out"
    assert main(["session", str(folder), "--out", str(out), "--no-video", "--no-audio"]) == 0

    session_dirs = list(out.glob("*_session_Training_6_Dec"))
    assert len(session_dirs) == 1
    md = (session_dirs[0] / "session.md").read_text(encoding="utf-8")
    assert md.count("[report](") == 3  # three analysed clips link to their reports
    block = md.split("```")[1]
    assert block.strip().startswith("VIDEO ANALYSIS |")
    assert "CLIP warmup.MOV: no strokes found" in block
    assert "FAULT [A] serve_no_upward_drive" in block
    compare_line = next(line for line in block.splitlines() if line.startswith("COMPARE First vs second serve"))
    assert "clear changes" in compare_line and "Hip rise" in compare_line
    # the forehand clip is good technique
    fh = block.split("CLIP forehand_basket")[1].splitlines()[1]
    assert "No big faults" in fh
