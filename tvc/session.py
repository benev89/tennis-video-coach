"""A whole session folder: analyse every clip, compare automatically, one block for the AI coach.

Per-clip settings come from words in the file name (rename the iPhone files once):

    serve_1st.MOV         serve, first serves
    serve_2nd.MOV         serve, second serves      -> compared with serve_1st automatically
    forehand_basket.MOV   forehands from the basket
    rally_side.MOV        rally, filmed from the side
    match_set1.MOV        match play                -> compared with a practice clip of the same view

Recognised words: side / back, drill / rally / match, serve / forehand (fh) / backhand (bh),
first (1st) / second (2nd). Anything else is ignored; missing words fall back to the
command-line options (default: back view, drill, automatic stroke type).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

from .compare import _fmt, comparison_rows
from .pipeline import _slug, analyze_clip
from .report import today

VIDEO_EXT = {".mov", ".mp4", ".m4v"}
STROKES = {"serve": "serve", "serves": "serve", "forehand": "forehand", "forehands": "forehand", "fh": "forehand",
           "backhand": "backhand", "backhands": "backhand", "bh": "backhand"}


def clip_settings(name: str, args) -> dict:
    words = set(re.split(r"[^a-z0-9]+", Path(name).stem.lower()))
    view = "side" if "side" in words else "back" if "back" in words else args.view
    context = next((c for c in ("match", "rally", "drill") if c in words), args.context)
    stroke = next((STROKES[w] for w in words if w in STROKES), args.stroke)
    serve_kind = "first" if words & {"first", "1st"} else "second" if words & {"second", "2nd"} else None
    if serve_kind and stroke == "auto":
        stroke = "serve"
    return {"view": view, "context": context, "stroke": stroke, "serve_kind": serve_kind}


def find_videos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)


def run_session(folder: Path, args) -> int:
    if not folder.is_dir():
        print(f"Folder not found: {folder}")
        return 1
    videos = find_videos(folder)
    if not videos:
        print(f"No .mov/.mp4 videos in {folder}")
        return 1
    label = args.label or _slug(folder.name)
    session_dir = Path(args.out) / f"{today()}_session_{label}"
    session_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    for n, video in enumerate(videos, 1):
        cs = clip_settings(video.name, args)
        print(f"\n=== Clip {n}/{len(videos)}: {video.name} ({cs['view']} view, {cs['context']}, stroke: {cs['stroke']}) ===")
        clip_args = copy.copy(args)
        clip_args.view, clip_args.context, clip_args.stroke = cs["view"], cs["context"], cs["stroke"]
        clip_args.label = _slug(video.stem)
        try:
            code, out_dir = analyze_clip(video, clip_args, out_root=session_dir)
        except Exception as e:  # keep going: one broken clip must not lose the whole session
            print(f"Failed: {e}")
            code, out_dir = 3, None
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) if out_dir else None
        clips.append({"video": video.name, **cs, "code": code, "dir": out_dir, "summary": summary})

    comparisons = auto_comparisons(clips)
    report = write_session_report(session_dir, label, clips, comparisons)
    print(f"\nSession done: {sum(c['summary'] is not None for c in clips)}/{len(clips)} clips analysed. Open {report}")
    return 0 if any(c["summary"] for c in clips) else 2


def auto_comparisons(clips: list[dict]) -> list[dict]:
    ok = [c for c in clips if c["summary"]]
    out = []
    first = next((c for c in ok if c["serve_kind"] == "first"), None)
    second = next((c for c in ok if c["serve_kind"] == "second" and (not first or c["view"] == first["view"])), None)
    if first and second:
        out.append({"title": "First vs second serve", "a": first, "b": second})
    for m in (c for c in ok if c["context"] == "match"):
        practice = next((c for c in ok if c["context"] != "match" and c["view"] == m["view"]
                         and set(c["summary"]["tracked"]) & set(m["summary"]["tracked"])), None)
        if practice:
            out.append({"title": f"Practice ({practice['video']}) vs match ({m['video']})", "a": practice, "b": m})
    for comp in out:
        comp["rows"] = comparison_rows(comp["a"]["summary"], comp["b"]["summary"])
    return out


def _clip_lines(c: dict) -> list[str]:
    s = c["summary"]
    if not s:
        why = "no strokes found" if c["code"] == 2 else "analysis failed"
        return [f"CLIP {c['video']}: {why}"]
    counts = {}
    for r in s["strokes"]:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    lines = [f"CLIP {s['label']} ({c['view']}, {c['context']}): " + ", ".join(f"{v} {k}" for k, v in counts.items())]
    for f in s["findings"]:
        lines.append(f"  FAULT [{f['grade']}] {f['id']}: {f['title']} ({f['n_fault']}/{f['n_measured']})")
    if not s["findings"]:
        lines.append("  No big faults in what this clip can show.")
    sig = [x["id"] for x in s.get("experimental", []) if x.get("fired")]
    if sig:
        lines.append("  Experimental signals (unvalidated): " + ", ".join(sig))
    return lines


def _comparison_line(comp: dict) -> str:
    clear = [r for r in comp["rows"] if r["clear"]]
    if not clear:
        return f"COMPARE {comp['title']}: no clear change"
    parts = [f"{r['name']} ({r['stroke']}) {_fmt(r['a'], r['unit'])} -> {_fmt(r['b'], r['unit'])}" for r in clear]
    return f"COMPARE {comp['title']}: clear changes: " + "; ".join(parts)


def coach_block(label: str, clips: list[dict], comparisons: list[dict]) -> str:
    lines = [f"VIDEO ANALYSIS | {today()} | session {label} | {len(clips)} clips"]
    for c in clips:
        lines += _clip_lines(c)
    for comp in comparisons:
        lines.append(_comparison_line(comp))
    lines.append("Coach instruction: pick ONE priority for the whole session (highest grade, most clips); link it to my "
                 "coach cues and journal; one tool, one drill; log one video-log entry per clip.")
    return "\n".join(lines)


def write_session_report(session_dir: Path, label: str, clips: list[dict], comparisons: list[dict]) -> Path:
    L = [f"# Tennis session: {label}", "", f"{today()} · {len(clips)} clips", "", "## Clips", "",
         "| Clip | View | Context | Strokes | Priority | Report |", "| --- | --- | --- | ---: | --- | --- |"]
    for c in clips:
        s = c["summary"]
        if not s:
            why = "no strokes found" if c["code"] == 2 else "analysis failed"
            L.append(f"| {c['video']} | {c['view']} | {c['context']} | 0 | {why} | |")
            continue
        top = next((f["title"] for f in s["findings"] if f["id"] == s["priority"]), "no big faults")
        rel = c["dir"].relative_to(session_dir).as_posix()
        L.append(f"| {c['video']} | {c['view']} | {c['context']} | {len(s['strokes'])} | {top} | [report]({rel}/report.md) |")
    L.append("")
    if comparisons:
        L += ["## Automatic comparisons", ""]
        for comp in comparisons:
            L += [f"### {comp['title']}", "", "| Measurement | Stroke | A | B | Clear change? |",
                  "| --- | --- | ---: | ---: | --- |"]
            for r in comp["rows"]:
                verdict = "too few strokes" if r["clear"] is None else ("**yes**" if r["clear"] else "no")
                L.append(f"| {r['name']} | {r['stroke']} | {_fmt(r['a'], r['unit'])} | {_fmt(r['b'], r['unit'])} | {verdict} |")
            L.append("")
    L += ["## For my AI coach (paste into Health & Fitness)", "", "```", coach_block(label, clips, comparisons), "```", ""]
    path = session_dir / "session.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def add_parser(sub, common, analysis_options) -> None:
    sp: argparse.ArgumentParser = sub.add_parser("session", help="analyse every clip in a folder, compare automatically")
    sp.add_argument("folder", help="folder with the session's videos (name them e.g. serve_1st.MOV, rally.MOV)")
    common(sp, video=False)
    analysis_options(sp)
