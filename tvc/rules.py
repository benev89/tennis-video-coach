"""Apply the evidence rulebook (evidence/faults.yaml) to per-stroke measurements."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

GRADE_ORDER = {"A": 0, "B": 1, "C": 2}
MIN_QUALITY = 0.8


def load_rulebook(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _as_list(x) -> list:
    return x if isinstance(x, list) else [x]


def _metrics_in(cond: dict) -> list[str]:
    if "all" in cond:
        return [m for c in cond["all"] for m in _metrics_in(c)]
    return [cond["metric"]]


def _check(cond: dict, row: dict) -> bool | None:
    """True = fault present, False = OK, None = could not be measured."""
    if "all" in cond:
        results = [_check(c, row) for c in cond["all"]]
        if any(r is None for r in results):
            return None
        return all(results)
    v = row.get(cond["metric"])
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    if "below" in cond:
        return v < cond["below"]
    if "above" in cond:
        return v > cond["above"]
    raise ValueError(f"Rule condition needs 'below' or 'above': {cond}")


def evaluate(rows: list[dict], book: dict, view: str, context: str) -> dict:
    defaults = book.get("defaults", {})
    out = {"findings": [], "passed": [], "skipped": [], "experimental": []}
    for rule in book["faults"]:
        strokes = _as_list(rule["stroke"])
        base = {"id": rule["id"], "title": rule["title"], "stroke": strokes, "grade": rule["grade"],
                "experimental": bool(rule.get("experimental"))}
        candidates = [r for r in rows if r["type"] in strokes]
        if not candidates:
            out["skipped"].append({**base, "reason": "no strokes of this type in the clip"})
            continue
        if view not in rule.get("views", ["side", "back"]):
            out["skipped"].append({**base, "reason": f"needs a {' or '.join(rule['views'])} view (this clip: {view})"})
            continue
        if "contexts" in rule and context not in rule["contexts"]:
            out["skipped"].append({**base, "reason": f"needs a {' or '.join(rule['contexts'])} clip (this clip: {context})"})
            continue
        valid = [r for r in candidates if r.get("tracking_quality", 0) >= MIN_QUALITY]
        if rule.get("needs_audio_contact"):
            valid = [r for r in valid if r.get("contact_source") == "audio"]
        checks = [(r, _check(rule["when"], r)) for r in valid]
        measured = [(r, c) for r, c in checks if c is not None]
        min_strokes = rule.get("min_strokes", defaults.get("min_strokes", 4))
        if len(measured) < min_strokes:
            reason = f"only {len(measured)} measurable strokes (need {min_strokes})"
            if rule.get("needs_audio_contact"):
                reason += "; needs contact timing from the ball sound, which was missing or unclear"
            out["skipped"].append({**base, "reason": reason})
            continue
        faulty = [r for r, c in measured if c]
        share = len(faulty) / len(measured)
        metrics = _metrics_in(rule["when"])
        values = sorted(r[metrics[0]] for r, _ in measured)
        res = {
            **base,
            "n_measured": len(measured),
            "n_fault": len(faulty),
            "share": round(share, 2),
            "metric": metrics[0],
            "median_value": values[len(values) // 2],
            "rule": rule,
            "example_strokes": [r["stroke_no"] for r in faulty[:3]],
        }
        fired = share >= rule.get("min_share", defaults.get("min_share", 0.6))
        if rule.get("experimental"):
            # shown separately, never used as priority: not yet validated on real video
            out["experimental"].append({**res, "fired": fired})
        elif fired:
            out["findings"].append(res)
        else:
            out["passed"].append(res)
    # priority: evidence grade first; a low measurement confidence counts one grade lower
    out["findings"].sort(key=lambda f: (GRADE_ORDER.get(f["grade"], 9) + (f["rule"].get("confidence") == "low"),
                                        -f["share"]))
    out["priority"] = out["findings"][0]["id"] if out["findings"] else None
    return out
