"""Write the human/AI-coach report, the CSV and the JSON summary."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

METRIC_INFO = {
    "knee_flex_max_deg": ("Max knee bend", "deg", "bend of the more-bent knee; 0 = straight leg"),
    "front_knee_flex_max_deg": ("Front knee bend (serve)", "deg", ""),
    "elbow_at_contact_deg": ("Elbow angle at contact", "deg", "180 = fully straight"),
    "contact_height": ("Contact height above shoulders", "torso", "about 1.1 = straight arm overhead"),
    "toss_arm_reach": ("Tossing hand height above shoulders", "torso", "about 1.1 = arm straight up"),
    "toss_arm_drop_before_contact_s": ("Tossing arm drops before contact", "s", ""),
    "leg_drive_hip_rise": ("Hip rise from loading to contact", "torso", "upward leg drive"),
    "shoulder_tilt_at_loading_deg": ("Shoulder tilt at loading (back view)", "deg", ""),
    "shoulder_turn_deg": ("Shoulder rotation", "deg", "total range from backswing to contact"),
    "hip_turn_deg": ("Hip rotation", "deg", "total range from backswing to contact"),
    "contact_forward": ("Contact in front of hips", "torso", "negative = behind the hips"),
    "free_arm_extension": ("Free arm extension in the turn", "ratio", "1.0 = fully straight"),
    "finish_height": ("Finish height above shoulders", "torso", "negative = finishes below shoulders"),
    "post_contact_travel": ("Hand travel after contact (0.4 s)", "torso", ""),
    "speed_kept_after_contact": ("Swing speed kept 0.08 s after contact", "ratio", "low = braking at contact"),
    "wrist_speed_peak": ("Peak hand speed", "torso/s", "body-size-scaled proxy, not racket speed"),
    "leg_compression": ("Getting low (hip lowering)", "ratio", "0.10 = hips 10% lower than standing tall"),
    "loading_pause_s": ("Pause at the bottom of the knee bend", "s", "long pause wastes leg energy"),
    "legs_to_contact_s": ("Lowest point to contact", "s", ""),
    "shoulder_tilt_max_deg": ("Shoulder tilt (shoulder over shoulder)", "deg", "back view"),
    "elbow_abduction_deg": ("Elbow height in racket drop", "deg", "90 = elbow at shoulder height"),
    "landing_forward": ("Landing into the court", "torso", "how far the feet travel forward"),
    "trunk_lean_back_deg": ("Trunk leaning away at contact", "deg", "+ = leaning back"),
    "contact_spacing": ("Contact distance from the body", "torso", "back view; small = jammed"),
    "hips_lead_shoulders_s": ("Hips rotate before shoulders by", "s", "+ = correct order"),
    "recovery_travel": ("Feet movement after the shot", "torso", "recovery steps"),
    "split_step_vs_opponent_s": ("Split-step landing vs opponent's hit", "s", "+ = after the hit"),
    "feet_travel": ("Feet movement before the shot", "torso", ""),
    "split_step_hop": ("Split-step hop height", "torso", ""),
}

LIMITS = (
    "Single phone camera, so all values are estimates. Rotation and arm-extension values come from MediaPipe's "
    "3D guess and are the least precise. Hand speed is a body proxy, not racket or ball speed. Ball, racket and "
    "shot outcome are not measured. The thresholds are deliberately generous: they only catch big faults, never "
    "fine-tuning. Not a medical or injury assessment."
)


def _fmt(v, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if unit == "deg":
        return f"{v:.0f} deg"
    if unit == "s":
        return f"{v:.2f} s"
    return f"{v:.2f}"


def _stats(values: list[float]) -> tuple[float, float, float, int]:
    v = np.array([x for x in values if isinstance(x, (int, float)) and math.isfinite(x)])
    if not len(v):
        return float("nan"), float("nan"), float("nan"), 0
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return float(med), float(q1), float(q3), len(v)


def tracked_stats(rows: list[dict], book: dict) -> dict:
    out = {}
    for stroke, metrics in book.get("tracked_metrics", {}).items():
        good = [r for r in rows if r["type"] == stroke and r.get("tracking_quality", 0) >= 0.8]
        if not good:
            continue
        out[stroke] = {}
        for m in metrics:
            med, q1, q3, n = _stats([r.get(m) for r in good])
            if n:
                out[stroke][m] = {"median": round(med, 3), "q1": round(q1, 3), "q3": round(q3, 3), "n": n}
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_report(out_dir: Path, label: str, settings: dict, rows: list[dict], ev: dict, book: dict,
                 quality: dict, keyframes: dict[str, str]) -> Path:
    sources = book.get("sources", {})
    stats = tracked_stats(rows, book)
    counts = Counter(r["type"] for r in rows)
    L: list[str] = []
    L.append(f"# Tennis video analysis: {label}")
    L.append("")
    L.append(f"{settings['date']} · clip `{settings['video']}` · {settings['view']} view · {settings['context']} · "
             f"{settings['hand']}-handed")
    L.append("")
    L.append("## Bottom line")
    L.append("")
    if ev["findings"]:
        top = ev["findings"][0]
        L.append(f"**Priority: {top['title']}.** Seen in {top['n_fault']} of {top['n_measured']} "
                 f"{'/'.join(top['stroke'])} strokes, evidence grade {top['grade']}.")
        L.append(f"Ask your coach: *{top['rule']['coach_question']}*")
        if len(ev["findings"]) > 1:
            L.append("")
            L.append(f"{len(ev['findings']) - 1} more big fault(s) below. Work on one at a time.")
    else:
        L.append("**No big faults found** in what this clip can show. That is a real result: at your level the "
                 "gains are more likely in shot choice, consistency and pressure, not in gross mechanics. "
                 "See 'Checked and fine' for what was tested.")
    L.append("")

    if ev["findings"]:
        L.append("## Big faults found")
        L.append("")
        for n, f in enumerate(ev["findings"], 1):
            r = f["rule"]
            info = METRIC_INFO.get(f["metric"], (f["metric"], "", ""))
            L.append(f"### {n}. {f['title']}")
            L.append("")
            L.append(f"- **Seen in:** {f['n_fault']}/{f['n_measured']} {'/'.join(f['stroke'])} strokes "
                     f"(e.g. #{', #'.join(map(str, f['example_strokes']))})")
            L.append(f"- **Evidence:** grade {f['grade']} · measurement confidence: {r.get('confidence', 'n/a')}")
            L.append(f"- **Why it matters:** {r['why']}")
            L.append(f"- **Measured:** median {info[0].lower()} = {_fmt(f['median_value'], info[1])} "
                     f"(fault rule: {_rule_text(r['when'])})")
            L.append(f"- **Ask your coach:** {r['coach_question']}")
            if r.get("fitness_link"):
                L.append(f"- **Gym link:** {r['fitness_link']}")
            L.append("- **Sources:** " + "; ".join(sources[s]["cite"] for s in r["sources"] if s in sources))
            kf = keyframes.get(f["id"])
            if kf:
                L.append("")
                L.append(f"![{f['title']}]({kf})")
            L.append("")

    if ev.get("experimental"):
        L.append("## Experimental signals (not used for the priority)")
        L.append("")
        L.append("These checks are not yet validated on real video. Treat them as hints to look at the keyframes.")
        L.append("")
        for x in ev["experimental"]:
            state = "**signal**" if x["fired"] else "no signal"
            L.append(f"- {x['title']}: {state} ({x['n_fault']}/{x['n_measured']} strokes, grade {x['grade']})")
        L.append("")

    if ev["passed"]:
        L.append("## Checked and fine")
        L.append("")
        for p in ev["passed"]:
            L.append(f"- {p['title']}: not a pattern ({p['n_fault']}/{p['n_measured']} strokes, grade {p['grade']})")
        L.append("")
    if ev["skipped"]:
        L.append("## Not checked in this clip")
        L.append("")
        absent = [s for s in ev["skipped"] if s["reason"] == "no strokes of this type in the clip"]
        for s in ev["skipped"]:
            if s not in absent:
                L.append(f"- {s['title']}: {s['reason']}")
        if absent:
            kinds = sorted({k for s in absent for k in s["stroke"]})
            L.append(f"- {len(absent)} checks for {'/'.join(kinds)}: no such strokes in this clip")
        L.append("")

    if stats:
        L.append("## Numbers to track over time (not judged)")
        L.append("")
        L.append("Use these to compare yourself: practice vs match, before vs after a lesson (`tvc compare`).")
        L.append("")
        for stroke, ms in stats.items():
            L.append(f"**{stroke.capitalize()}** ({counts.get(stroke, 0)} strokes)")
            L.append("")
            L.append("| Measurement | Median | Middle 50% | Note |")
            L.append("| --- | ---: | ---: | --- |")
            for m, s in ms.items():
                name, unit, note = METRIC_INFO.get(m, (m, "", ""))
                L.append(f"| {name} | {_fmt(s['median'], unit)} | {_fmt(s['q1'], unit)} to {_fmt(s['q3'], unit)} | {note} |")
            L.append("")

    L.append("## Data quality")
    L.append("")
    L.append(f"- Frames with a tracked body: {quality['tracked_share']:.0%} (analysed at {quality['fps']:.0f} fps)")
    L.append("- Strokes found: " + ", ".join(f"{v} {k}" for k, v in counts.items()) if rows else "- Strokes found: none")
    L.append(f"- Contact timing from ball sound: {quality['audio_contacts']}/{len(rows)} strokes "
             f"(the rest use the hand-speed peak)")
    L.append(f"- Strokes excluded for poor tracking: {quality['excluded']}")
    L.append("- **Check `annotated.mp4` once:** every number should sit on one real stroke. If not, see the README "
             "(troubleshooting).")
    L.append("")

    L.append("## For my AI coach (paste into Health & Fitness)")
    L.append("")
    L.append("```")
    L.append(coach_block(label, settings, rows, ev, counts))
    L.append("```")
    L.append("")
    L.append("## Limits")
    L.append("")
    L.append(LIMITS)
    L.append("")
    path = out_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def _rule_text(cond: dict) -> str:
    if "all" in cond:
        return " and ".join(_rule_text(c) for c in cond["all"])
    name = METRIC_INFO.get(cond["metric"], (cond["metric"],))[0].lower()
    if "below" in cond:
        return f"{name} below {cond['below']}"
    return f"{name} above {cond['above']}"


def coach_block(label: str, settings: dict, rows: list[dict], ev: dict, counts: Counter) -> str:
    lines = [
        f"VIDEO ANALYSIS | {settings['date']} | {label} | {settings['context']} | {settings['view']} view",
        "Strokes: " + (", ".join(f"{v} {k}" for k, v in counts.items()) or "none"),
    ]
    if ev["findings"]:
        for f in ev["findings"]:
            lines.append(f"FAULT [{f['grade']}] {f['id']}: {f['title']} ({f['n_fault']}/{f['n_measured']})")
        lines.append(f"Priority: {ev['priority']}")
    else:
        lines.append("No big faults in what this clip can show.")
    if ev["passed"]:
        lines.append("Checked OK: " + ", ".join(p["id"] for p in ev["passed"]))
    sig = [x["id"] for x in ev.get("experimental", []) if x["fired"]]
    if sig:
        lines.append("Experimental signals (unvalidated, do not prioritise): " + ", ".join(sig))
    if ev["skipped"]:
        lines.append("Not checkable here: " + ", ".join(s["id"] for s in ev["skipped"]))
    lines.append("Coach instruction: link the priority to my coach cues and journal; one tool, one drill.")
    return "\n".join(lines)


def write_summary(out_dir: Path, label: str, settings: dict, rows: list[dict], ev: dict, book: dict,
                  quality: dict) -> Path:
    def strip(items):
        return [{k: v for k, v in i.items() if k != "rule"} for i in items]

    data = {
        "label": label,
        "settings": settings,
        "quality": quality,
        "priority": ev["priority"],
        "findings": strip(ev["findings"]),
        "passed": strip(ev["passed"]),
        "skipped": ev["skipped"],
        "experimental": strip(ev.get("experimental", [])),
        "tracked": tracked_stats(rows, book),
        "strokes": rows,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def today() -> str:
    return date.today().isoformat()
