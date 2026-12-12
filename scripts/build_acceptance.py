"""Build the 45-line acceptance survey and its independent sounding sheets.

The survey JSON holds the agreed segment plan plus one depth sounding per
grid point (raw depth + echo features).  The sounding-sheet JSON is the
independent reference the inspector cross-checks against: it is derived
from the survey plan alone, never from model output.  The builder validates
a fresh delivery review against the sheet before writing anything, so the
shipped pair is guaranteed to agree.

Run once at provisioning time; the fixed seed makes it reproducible.
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.devices import DeviceRegistry
from sonarlake.model import SonarModel
from sonarlake.review import (
    KIND_EVIDENCE, KIND_LOW_SUPPORT, KIND_MISSING, MIN_SUPPORT,
    RELEASE, RETURN, check_against_sounding_sheet, review_delivery,
    review_line,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB_DIR = os.path.join(ROOT, "data", "calibration")
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
SURVEY_PATH = os.path.join(CALIB_DIR, "acceptance_survey.json")
SHEET_PATH = os.path.join(CALIB_DIR, "sounding_sheets.json")

LINE_COUNT = 45
CELL_SIZE_M = 2.0
SEED = 20261212
SEGMENT_LENGTHS = (8, 6, 9, 7)
TOL = 0.0002


def _clamp_features(f):
    f[1] = min(max(f[1], 0.0), 0.45)
    f[2] = min(max(f[2], 0.0), 1.0)
    return [round(v, 6) for v in f]


def _flat_features(rng, model):
    proto = model.prototypes["flat"]
    return _clamp_features([
        model.mu[j] + model.sigma[j] * (proto[j] + rng.uniform(-0.08, 0.08))
        for j in range(8)
    ])


def _low_support_features(rng, model):
    """Features near the flat/shoal decision boundary: real echo, but the
    model cannot back either class strongly enough."""
    pf = model.prototypes["flat"]
    ps = model.prototypes["shoal"]
    t = 0.5 + rng.uniform(-0.01, 0.01)
    return _clamp_features([
        model.mu[j] + model.sigma[j] * (pf[j] * (1.0 - t) + ps[j] * t)
        for j in range(8)
    ])


def _missing_features(rng):
    f = [
        rng.uniform(0.05, 0.30),
        rng.uniform(0.990, 0.999),
        0.0,
        rng.uniform(0.10, 0.60),
    ]
    f += [rng.uniform(0.02, 0.20) for _ in range(4)]
    return [round(v, 6) for v in f]


def _plan_segments(n):
    segs = []
    start = 0
    k = 0
    while start < n:
        length = SEGMENT_LENGTHS[k % len(SEGMENT_LENGTHS)]
        if n - start - length < 3:
            length = n - start
        segs.append((start, start + length - 1))
        start += length
        k += 1
    return segs


def build_lines(model, registry):
    rng = random.Random(SEED)
    lines = []
    sheet_lines = []
    for i in range(LINE_COUNT):
        line_id = "A%02d" % (i + 1)
        device_id = "SSS-MK2-A" if i % 2 == 0 else "SSS-LEGACY-B"
        profile = registry.get(device_id)
        along_axis = "x" if i % 2 == 0 else "y"
        across = 10.0 + 5.0 * i
        n = 24 + (i * 7) % 17
        segs = _plan_segments(n)
        nseg = len(segs)

        first_missing = 1 + (i % (nseg - 1))
        missing_idx = {first_missing}
        if i % 3 == 0 and nseg >= 4:
            second = (first_missing + 2) % nseg
            if second not in (0, first_missing):
                missing_idx.add(second)
        low_idx = None
        if i % 9 == 4:
            for cand in range(1, nseg):
                if cand not in missing_idx:
                    low_idx = cand
                    break

        soundings = []
        sheet_segments = []
        sheet_missing = []
        for k, (s, e) in enumerate(segs):
            seg_id = "%s-s%d" % (line_id, k)
            if k in missing_idx:
                kind, verdict = KIND_MISSING, RETURN
            elif k == low_idx:
                kind, verdict = KIND_LOW_SUPPORT, RETURN
            else:
                kind, verdict = KIND_EVIDENCE, RELEASE
            sheet_segments.append({
                "segment_id": seg_id, "start_index": s, "end_index": e,
                "verdict": verdict, "kind": kind,
            })
            for idx in range(s, e + 1):
                along = idx * CELL_SIZE_M
                if along_axis == "x":
                    x_m, y_m = along, across
                else:
                    x_m, y_m = across, along
                if k in missing_idx:
                    raw_depth = profile.no_echo_value
                    features = _missing_features(rng)
                else:
                    true_depth = 5.0 + 0.3 * ((idx + i) % 7) \
                        + rng.uniform(-0.05, 0.05)
                    if device_id == "SSS-LEGACY-B":
                        true_depth -= 10.0  # offset datum
                    raw_depth = round(true_depth, 3)
                    if k == low_idx:
                        features = _low_support_features(rng, model)
                    else:
                        features = _flat_features(rng, model)
                soundings.append({
                    "point_id": "%s-p%02d" % (line_id, idx),
                    "index": idx,
                    "x_m": x_m,
                    "y_m": y_m,
                    "raw_depth": raw_depth,
                    "features": features,
                })
            if k in missing_idx:
                if along_axis == "x":
                    bounds = [s * CELL_SIZE_M, across,
                              (e + 1) * CELL_SIZE_M, across + CELL_SIZE_M]
                else:
                    bounds = [across, s * CELL_SIZE_M,
                              across + CELL_SIZE_M, (e + 1) * CELL_SIZE_M]
                sheet_missing.append({
                    "segment_id": seg_id,
                    "start_index": s,
                    "end_index": e,
                    "cell_indices": list(range(s, e + 1)),
                    "bounds_m": bounds,
                })

        lines.append({
            "line_id": line_id,
            "device_id": device_id,
            "along_axis": along_axis,
            "segments": [
                {"segment_id": "%s-s%d" % (line_id, k),
                 "start_index": s, "end_index": e}
                for k, (s, e) in enumerate(segs)
            ],
            "soundings": soundings,
        })
        sheet_missing.sort(key=lambda m: m["start_index"])
        sheet_lines.append({
            "line_id": line_id,
            "segments": sheet_segments,
            "missing": sheet_missing,
        })
    survey = {"cell_size_m": CELL_SIZE_M, "lines": lines}
    sheet = {"lines": sheet_lines}
    return survey, sheet


def validate(survey, sheet, model, registry):
    from sonarlake.review import SectionLine, AgreedSegment, Sounding
    lines = []
    for raw in survey["lines"]:
        snd = [Sounding(
            point_id=s["point_id"], line_id=raw["line_id"], index=s["index"],
            x_m=s["x_m"], y_m=s["y_m"], raw_depth=s["raw_depth"],
            features=s["features"], device_id=raw["device_id"],
        ) for s in raw["soundings"]]
        segs = [AgreedSegment(**g) for g in raw["segments"]]
        lines.append(SectionLine(
            line_id=raw["line_id"], device_id=raw["device_id"],
            along_axis=raw["along_axis"], cell_size_m=survey["cell_size_m"],
            segments=segs, soundings=snd))

    delivery = review_delivery(lines, model, registry)
    report = check_against_sounding_sheet(delivery, sheet)
    if not report["all_match"]:
        raise SystemExit("sheet validation failed: %s" % report["mismatches"])

    # mixed batch vs single-line inference, point by point
    worst = 0.0
    for line in lines:
        solo = review_line(line, model, registry)
        mixed = delivery.line_reviews[line.line_id]
        for a, b in zip(mixed.points, solo.points):
            assert (a.support is None) == (b.support is None)
            if a.support is not None:
                worst = max(worst, abs(a.support - b.support))
    if worst > TOL:
        raise SystemExit("mixed batch diverges from single-line: %g" % worst)

    # crafted feature sanity: confident flats, genuinely borderline lows
    for line in lines:
        for seg in delivery.line_reviews[line.line_id].segments:
            if seg.kind == KIND_EVIDENCE:
                assert seg.min_support >= 0.9, (line.line_id, seg.segment_id)
            elif seg.kind == KIND_LOW_SUPPORT:
                assert 0.3 < seg.min_support < MIN_SUPPORT, (
                    line.line_id, seg.segment_id)
    return report, worst


def main():
    model = SonarModel.load(MODEL_PATH)
    registry = DeviceRegistry.load()
    survey, sheet = build_lines(model, registry)
    report, worst = validate(survey, sheet, model, registry)
    with open(SURVEY_PATH, "w", encoding="utf-8") as fh:
        json.dump(survey, fh, indent=1)
    with open(SHEET_PATH, "w", encoding="utf-8") as fh:
        json.dump(sheet, fh, indent=1)
    print("acceptance survey: %d lines -> %s" % (LINE_COUNT, SURVEY_PATH))
    print("sounding sheets  : %d lines -> %s" % (LINE_COUNT, SHEET_PATH))
    print("validation       : %d/%d lines, %d segments, %d missing intervals "
          "all match; mixed-vs-single worst diff %.3g" % (
              report["lines_checked"], LINE_COUNT,
              report["segments_checked"], report["missing_checked"], worst))


if __name__ == "__main__":
    main()
