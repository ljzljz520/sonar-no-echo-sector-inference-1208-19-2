"""Checks against field calibration records.

Two different checks are kept separate on purpose:
  * whole-cell substrate class agreement,
  * sub-cell confidence-region coverage.
They answer different questions and must not be merged into one pass/fail.
"""

from __future__ import annotations

import json
import os

from .imaging import read_png
from .survey import confident_fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD_PATH = os.path.join(ROOT, "data", "calibration", "field_calibration.json")


def load_field_records(path=FIELD_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)["records"]


def check_cell_classes(model, registry=None, path=FIELD_PATH):
    """Whole-cell class vs field label for every shipped sample."""
    results = []
    for rec in load_field_records(path):
        pixels = read_png(os.path.join(ROOT, "data", rec["file"]))[1]
        label, probs = model.classify(pixels)
        results.append({
            "file": rec["file"],
            "field_class": rec["field_class"],
            "predicted": label,
            "match": label == rec["field_class"],
            "margin": round(max(probs) - sorted(probs)[-2], 4),
        })
    return results


def check_confidence_regions(model, path=FIELD_PATH):
    """Confidence-region coverage per cell vs its field requirement."""
    results = []
    for rec in load_field_records(path):
        pixels = read_png(os.path.join(ROOT, "data", rec["file"]))[1]
        from .survey import Cell, evaluate_eligibility
        cell = Cell(cell_id=rec["file"], line_id="calib", index=0,
                    x_m=0.0, y_m=0.0, raw_depth=10.0,
                    pixels=pixels, device_id="SSS-MK2-A")
        fraction = confident_fraction(cell, model)
        required = rec["required_min_confident_patch_fraction"]
        results.append({
            "file": rec["file"],
            "confident_fraction": round(fraction, 3),
            "required": required,
            "pass": fraction + 1e-12 >= required,
        })
    return results


def check_no_evidence_zone_sizes(zone_a, zone_b, tol_m=1e-9):
    """Re-surveyed no-evidence cuts must have the same physical scale."""
    ax0, ay0, ax1, ay1 = zone_a.bounds_m
    bx0, by0, bx1, by1 = zone_b.bounds_m
    wa, ha = ax1 - ax0, ay1 - ay0
    wb, hb = bx1 - bx0, by1 - by0
    # lines run on perpendicular axes: swap axes before comparing extents
    dims_a = sorted((wa, ha))
    dims_b = sorted((wb, hb))
    return {
        "zone_a": zone_a.zone_id,
        "zone_b": zone_b.zone_id,
        "dims_a_m": [round(dims_a[0], 4), round(dims_a[1], 4)],
        "dims_b_m": [round(dims_b[0], 4), round(dims_b[1], 4)],
        "area_a_m2": round(zone_a.area_m2, 4),
        "area_b_m2": round(zone_b.area_m2, 4),
        "same_scale": (
            abs(dims_a[0] - dims_b[0]) <= tol_m
            and abs(dims_a[1] - dims_b[1]) <= tol_m
            and abs(zone_a.area_m2 - zone_b.area_m2) <= tol_m
        ),
    }
