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


def clear_change(a: np.ndarray, b: np.ndarray) -> bool | None:
    """Heuristic: the medians differ by more than half the typical spread, with >= 5 strokes each.

    Deliberately strict, because session-to-session camera differences alone
    move these numbers.
    """
    if len(a) < 5 or len(b) < 5:
        return None
    spread = (np.subtract(*np.percentile(a, [75, 25])) + np.subtract(*np.percentile(b, [75, 25]))) / 2
    return bool(abs(np.median(b) - np.median(a)) > max(0.5 * spread, 1e-9))


def compare(dir_a: Path, dir_b: Path, out: Path) -> Path:
    a, b = _load(dir_a), _load(dir_b)
    L = [f"# Compare: {a['label']} -> {b['label']}", ""]
    if a["settings"].get("view") != b["settings"].get("view"):
        L += ["**Warning:** the two clips use different camera views. Only compare fault shares, not numbers.", ""]
    strokes = sorted(set(a.get("tracked", {})) & set(b.get("tracked", {})))
    for stroke in strokes:
        L += [f"## {stroke.capitalize()}", "", "| Measurement | A | B | Clear change? |", "| --- | ---: | ---: | --- |"]
        for m in a["tracked"][stroke]:
            va, vb = _values(a, stroke, m), _values(b, stroke, m)
            if not len(va) or not len(vb):
                continue
            name, unit, _ = METRIC_INFO.get(m, (m, "", ""))
            cc = clear_change(va, vb)
            verdict = "too few strokes" if cc is None else ("**yes**" if cc else "no")
            L.append(f"| {name} | {_fmt(float(np.median(va)), unit)} | {_fmt(float(np.median(vb)), unit)} | {verdict} |")
        L.append("")
    fa = {f["id"]: f for f in a["findings"] + a["passed"]}
    fb = {f["id"]: f for f in b["findings"] + b["passed"]}
    common = [k for k in fa if k in fb]
    if common:
        L += ["## Big-fault share", "", "| Fault | A | B |", "| --- | ---: | ---: |"]
        for k in common:
            L.append(f"| {fa[k]['title']} | {fa[k]['n_fault']}/{fa[k]['n_measured']} | {fb[k]['n_fault']}/{fb[k]['n_measured']} |")
        L.append("")
    L += ["'Clear change' means the medians differ by more than half the typical spread. Smaller differences are "
          "within what camera position and tracking noise can explain.", ""]
    out.write_text("\n".join(L), encoding="utf-8")
    return out
