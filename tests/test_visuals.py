import numpy as np

from tvc.body import Body
from tvc.visuals import draw_skeleton, keyframe_strip, write_annotated_video

from .synth import make_track


def test_keyframes_and_annotated_video(tmp_path):
    import cv2
    import imageio_ffmpeg

    track, contacts = make_track("forehand", good=True, n_strokes=2, fps=30)
    src = tmp_path / "clip.mp4"
    w = imageio_ffmpeg.write_frames(str(src), (track.width, track.height), fps=30, codec="libx264",
                                    pix_fmt_in="rgb24", macro_block_size=2)
    w.send(None)
    for k in range(track.n):
        f = np.full((track.height, track.width, 3), 90, np.uint8)
        draw_skeleton(f, track.img[k])
        w.send(f[:, :, ::-1].copy())
    w.close()
    track.video_path = str(src)
    body = Body(track)

    strip = keyframe_strip(track, body.img, contacts[0], "forehand", tmp_path / "kf.jpg")
    img = cv2.imread(str(strip))
    assert img is not None and img.shape[0] == 420 and img.shape[1] > 400

    rows = [{"stroke_no": 1, "type": "forehand", "t_contact": contacts[0], "contact_source": "audio"}]
    out = tmp_path / "annotated.mp4"
    write_annotated_video(track, body.img, rows, out)
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - track.n) <= 2
