"""Compare two analysed sessions, e.g. practice vs match or before vs after a lesson."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .report import METRIC_INFO, _fmt


def _load(d: Path) -> dict:
    p = d / "summary.json" if d.is_dir() else d
    return json.loads(p.read_text(encoding="utf-8"))


def _values(summary: dict, stroke: str, metric: str) -> np.ndarray:
    v = [r.get(metric) for r in summary["strokes"]
         if r["type"] == stroke and r.get("tracking_quality", 0) >= 0.8]
    return np.array([x for x in v if isinstance(x, (int, float)) and math.isfinite(x)])


# smallest difference worth calling a change, per unit (below this it is noise for a phone camera)
MIN_EFFECT = {"deg": 5.0, "torso": 0.05, "s": 0.05, "ratio": 0.03, "torso/s": 0.5}


def clear_change(a: np.ndarray, b: np.ndarray, unit: str = "") -> bool | None:
    """Heuristic: with >= 5 strokes each, the medians differ by more than half the typical spread
    AND by more than a minimum meaningful amount for the unit.

    Deliberately strict, because session-to-session camera differences alone move these numbers.
    """
    if len(a) < 5 or len(b) < 5:
        return None
    spread = (np.subtract(*np.percentile(a, [75, 25])) + np.subtract(*np.percentile(b, [75, 25]))) / 2
    diff = abs(np.median(b) - np.median(a))
    return bool(diff > max(0.5 * spread, MIN_EFFECT.get(unit, 0.0), 1e-9))


def comparison_rows(a: dict, b: dict) -> list[dict]:
    """Per stroke type and tracked measurement: medians of A and B and whether the change is clear."""
    rows = []
    for stroke in sorted(set(a.get("tracked", {})) & set(b.get("tracked", {}))):
        for m in a["tracked"][stroke]:
            va, vb = _values(a, stroke, m), _values(b, stroke, m)
            if not len(va) or not len(vb):
                continue
            name, unit, _ = METRIC_INFO.get(m, (m, "", ""))
            rows.append({"stroke": stroke, "metric": m, "name": name, "unit": unit,
                         "a": float(np.median(va)), "b": float(np.median(vb)), "clear": clear_change(va, vb, unit)})
    return rows


def compare(dir_a: Path, dir_b: Path, out: Path) -> Path:
    a, b = _load(dir_a), _load(dir_b)
    L = [f"# Compare: {a['label']} -> {b['label']}", ""]
    if a["settings"].get("view") != b["settings"].get("view"):
        L += ["**Warning:** the two clips use different camera views. Only compare fault shares, not numbers.", ""]
    rows = comparison_rows(a, b)
    for stroke in sorted({r["stroke"] for r in rows}):
        L += [f"## {stroke.capitalize()}", "", "| Measurement | A | B | Clear change? |", "| --- | ---: | ---: | --- |"]
        for r in (r for r in rows if r["stroke"] == stroke):
            verdict = "too few strokes" if r["clear"] is None else ("**yes**" if r["clear"] else "no")
            L.append(f"| {r['name']} | {_fmt(r['a'], r['unit'])} | {_fmt(r['b'], r['unit'])} | {verdict} |")
        L.append("")
    fa = {f["id"]: f for f in a["findings"] + a["passed"]}
    fb = {f["id"]: f for f in b["findings"] + b["passed"]}
    common = [k for k in fa if k in fb]
    if common:
        L += ["## Big-fault share", "", "| Fault | A | B |", "| --- | ---: | ---: |"]
        for k in common:
            L.append(f"| {fa[k]['title']} | {fa[k]['n_fault']}/{fa[k]['n_measured']} | {fb[k]['n_fault']}/{fb[k]['n_measured']} |")
        L.append("")
    L += ["'Clear change' means the medians differ by more than half the typical spread and by a minimum amount "
          "(5 deg, 0.05 torso lengths, 0.05 s). Smaller differences are within what camera position and tracking "
          "noise can explain.", ""]
    out.write_text("\n".join(L), encoding="utf-8")
    return out
