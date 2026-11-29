"""One clip: pose tracking -> strokes -> measurements -> rulebook -> report."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np

from . import pose
from .body import Body
from .metrics import analyse_strokes
from .report import today, write_csv, write_report, write_summary
from .rules import evaluate, load_rulebook
from .segment import find_strokes, refine_with_audio
from .visuals import keyframe_strip, write_annotated_video


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "clip"


def analyze_clip(video: Path, args, out_root: Path | None = None) -> tuple[int, Path | None]:

    if not video.exists():
        print(f"Video not found: {video}")
        return 1, None
    label = args.label or _slug(video.stem)
    out_dir = Path(out_root or args.out) / f"{today()}_{label}"
    (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)

    print(f"1/4 Tracking body in {video.name} (first run per clip takes a while) ...")
    track = pose.extract_pose(video, Path(args.cache), Path(args.models), args.model, args.max_fps, args.slowmo_factor)
    body = Body(track, hand=args.hand, view=args.view)

    print("2/4 Finding strokes ...")
    events = find_strokes(body, min_gap_s=args.min_gap)
    audio_used = False
    if not args.no_audio:
        events, audio_used = refine_with_audio(events, video, args.slowmo_factor)
    if not events:
        print("No strokes found. Run `tvc check` on the clip to see whether the body is tracked.")
        return 2, None

    print(f"3/4 Measuring {len(events)} strokes and applying the evidence rulebook ...")
    rows = analyse_strokes(body, events, args.stroke)
    book = load_rulebook(Path(args.rulebook))
    ev = evaluate(rows, book, args.view, args.context)

    print("4/4 Writing report, keyframes and annotated video ...")
    keyframes = {}
    for f in ev["findings"]:
        stroke_no = f["example_strokes"][0]
        row = next(r for r in rows if r["stroke_no"] == stroke_no)
        name = f"keyframes/{f['id']}_stroke{stroke_no}.jpg"
        if keyframe_strip(track, body.img, row["t_contact"], row["type"], out_dir / name):
            keyframes[f["id"]] = name
    # one reference strip per stroke type, even without faults
    for stroke in sorted({r["type"] for r in rows} - {"unknown"}):
        r = next(r for r in rows if r["type"] == stroke)
        keyframe_strip(track, body.img, r["t_contact"], stroke, out_dir / f"keyframes/{stroke}_stroke{r['stroke_no']}.jpg")
    if not args.no_video:
        write_annotated_video(track, body.img, rows, out_dir / "annotated.mp4")

    settings = {"date": today(), "video": video.name, "view": args.view, "context": args.context,
                "hand": args.hand, "model": args.model, "stroke_mode": args.stroke}
    quality = {
        "tracked_share": float((~np.isnan(track.img[:, 23, 0])).mean()),
        "fps": track.fps,
        "audio_used": audio_used,
        "audio_contacts": sum(r["contact_source"] == "audio" for r in rows),
        "excluded": sum(r["tracking_quality"] < 0.8 for r in rows),
    }
    # landmarks for review/export; store only the file name, not the local path
    dataclasses.replace(track, video_path=Path(track.video_path).name).save(out_dir / "landmarks.npz")
    write_csv(rows, out_dir / "metrics.csv")
    write_summary(out_dir, label, settings, rows, ev, book, quality)
    report = write_report(out_dir, label, settings, rows, ev, book, quality, keyframes)
    print(f"\nDone. Open {report}")
    if ev["findings"]:
        print(f"Priority: {ev['findings'][0]['title']}")
    else:
        print("No big faults found in what this clip can show.")
    return 0, out_dir
