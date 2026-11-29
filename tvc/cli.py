"""Command line: `tvc check`, `tvc analyze`, `tvc compare`."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RULEBOOK = ROOT / "evidence" / "faults.yaml"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "clip"


def cmd_check(args) -> int:
    from .pose import extract_pose
    from .visuals import pose_check

    video = Path(args.video)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    track = extract_pose(video, Path(args.cache), Path(args.models), args.model, args.max_fps,
                         args.slowmo_factor, max_seconds=args.seconds)
    out = out_dir / f"{_slug(video.stem)}_pose_check.mp4"
    share = pose_check(track, out)
    print(f"Analysed at {track.fps:.0f} frames per real second, {track.width}x{track.height}.")
    print(f"Tracked the body in {share:.0%} of frames. Video: {out}")
    if share < 0.9:
        print("Below 90%: move the phone back so head and feet are always in frame, improve light, avoid people "
              "walking behind you.")
    return 0


def cmd_analyze(args) -> int:
    from .body import Body
    from .metrics import analyse_strokes
    from .pose import extract_pose
    from .report import today, write_csv, write_report, write_summary
    from .rules import evaluate, load_rulebook
    from .segment import find_strokes, refine_with_audio
    from .visuals import keyframe_strip, write_annotated_video

    video = Path(args.video)
    if not video.exists():
        print(f"Video not found: {video}")
        return 1
    label = args.label or _slug(video.stem)
    out_dir = Path(args.out) / f"{today()}_{label}"
    (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)

    print(f"1/4 Tracking body in {video.name} (first run per clip takes a while) ...")
    track = extract_pose(video, Path(args.cache), Path(args.models), args.model, args.max_fps, args.slowmo_factor)
    body = Body(track, hand=args.hand)

    print("2/4 Finding strokes ...")
    events = find_strokes(body, min_gap_s=args.min_gap)
    audio_used = False
    if not args.no_audio:
        events, audio_used = refine_with_audio(events, video, args.slowmo_factor)
    if not events:
        print("No strokes found. Run `tvc check` on the clip to see whether the body is tracked.")
        return 2

    print(f"3/4 Measuring {len(events)} strokes and applying the evidence rulebook ...")
    rows = analyse_strokes(body, events, args.view, args.stroke)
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
    write_csv(rows, out_dir / "metrics.csv")
    write_summary(out_dir, label, settings, rows, ev, book, quality)
    report = write_report(out_dir, label, settings, rows, ev, book, quality, keyframes)
    print(f"\nDone. Open {report}")
    if ev["findings"]:
        print(f"Priority: {ev['findings'][0]['title']}")
    else:
        print("No big faults found in what this clip can show.")
    return 0


def cmd_compare(args) -> int:
    from .compare import compare

    out = compare(Path(args.a), Path(args.b), Path(args.out))
    print(f"Wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tvc", description="Local tennis video coach (free, offline).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("video", help="video file from your phone (.mov or .mp4)")
        sp.add_argument("--model", choices=["lite", "full", "heavy"], default="heavy",
                        help="pose model: heavy = most accurate, lite = fastest")
        sp.add_argument("--max-fps", type=float, default=60.0, help="analyse at most this many frames per second")
        sp.add_argument("--slowmo-factor", type=float, default=1.0,
                        help="only if the file plays in slow motion at normal speed, e.g. 4 for 120 fps exported as 30")
        sp.add_argument("--cache", default=str(ROOT / ".cache"))
        sp.add_argument("--models", default=str(ROOT / "models"))
        sp.add_argument("--out", default=str(ROOT / "outputs"))

    c = sub.add_parser("check", help="5-second skeleton overlay to test your camera setup")
    common(c)
    c.add_argument("--seconds", type=float, default=5.0)
    c.set_defaults(func=cmd_check)

    a = sub.add_parser("analyze", help="full analysis and report")
    common(a)
    a.add_argument("--label", help="short name, e.g. serve_practice")
    a.add_argument("--hand", choices=["right", "left"], default="right")
    a.add_argument("--view", choices=["side", "back"], default="side",
                   help="side = camera at the side fence, back = camera behind you")
    a.add_argument("--context", choices=["drill", "rally", "match"], default="drill",
                   help="drill = basket/feeding or serve practice; rally/match enables footwork checks")
    a.add_argument("--stroke", choices=["auto", "forehand", "backhand", "serve"], default="auto",
                   help="force one stroke type for the whole clip (e.g. a serve-only clip)")
    a.add_argument("--min-gap", type=float, default=0.9, help="minimum seconds between two strokes")
    a.add_argument("--no-audio", action="store_true", help="ignore the sound track for contact timing")
    a.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    a.add_argument("--rulebook", default=str(RULEBOOK))
    a.set_defaults(func=cmd_analyze)

    k = sub.add_parser("compare", help="compare two analysed sessions")
    k.add_argument("a", help="first output folder (e.g. practice)")
    k.add_argument("b", help="second output folder (e.g. match)")
    k.add_argument("--out", default="compare.md")
    k.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
