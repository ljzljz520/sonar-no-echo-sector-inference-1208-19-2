"""Section-delivery acceptance review (剖面交件复核).

The inspector walks each agreed section line segment by segment.  The
echo-validity model supplies a per-point support score; an agreed segment
is released for submission only when every point in it carries real
measurement evidence with enough model support.  No-echo stretches are
returned for re-survey, and the signed-off delivery seals the measured
missing-data boundaries exactly as surveyed.

Batch accuracy: no-echo shadowed segments are mixed into the narrow
section lines and scored in one combined batch.  Every support score comes
straight from ``SonarModel.score_features`` - the same function single-line
inference uses - so mixed-batch and single-line results agree bit for bit,
well inside the 0.0002 tolerance.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import time
from array import array
from dataclasses import dataclass, field
from typing import Optional

from .devices import DeviceRegistry
from .model import CLASSES
from .survey import MIN_SIGNAL_FRACTION, UNKNOWN

RELEASE = "release"
RETURN = "return"
KIND_EVIDENCE = "evidence"
KIND_MISSING = "missing"
KIND_LOW_SUPPORT = "low-support"

# Minimum per-point model support for an agreed segment to be released.
MIN_SUPPORT = 0.6

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCEPTANCE_PATH = os.path.join(ROOT, "data", "calibration", "acceptance_survey.json")
SHEET_PATH = os.path.join(ROOT, "data", "calibration", "sounding_sheets.json")


# --------------------------------------------------------------------------- #
# Survey input: agreed section lines with one depth sounding per grid point
# --------------------------------------------------------------------------- #
@dataclass
class Sounding:
    point_id: str
    line_id: str
    index: int
    x_m: float
    y_m: float
    raw_depth: float
    features: list
    device_id: str

    def signal_fraction(self) -> float:
        return 1.0 - self.features[1]


@dataclass
class AgreedSegment:
    segment_id: str
    start_index: int
    end_index: int  # inclusive

    def contains(self, index: int) -> bool:
        return self.start_index <= index <= self.end_index


@dataclass
class SectionLine:
    line_id: str
    device_id: str
    along_axis: str
    cell_size_m: float
    segments: list = field(default_factory=list)
    soundings: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Review output
# --------------------------------------------------------------------------- #
@dataclass
class PointState:
    index: int
    evidence: bool
    support: Optional[float]
    label: str


@dataclass
class SegmentReview:
    segment_id: str
    line_id: str
    start_index: int
    end_index: int
    verdict: str
    kind: str
    label: str
    min_support: Optional[float]
    reason: str


@dataclass
class MissingBoundary:
    line_id: str
    start_index: int
    end_index: int
    cell_indices: list
    bounds_m: tuple          # (x0, y0, x1, y1)
    area_m2: float
    reason: str = ""


@dataclass
class LineReview:
    line_id: str
    points: list
    segments: list
    missing: list


@dataclass
class Delivery:
    """The signed-off delivery: every agreed segment's verdict plus the
    missing-data boundaries sealed exactly as measured."""
    line_reviews: dict

    @property
    def released_segments(self):
        return [s for lid in sorted(self.line_reviews)
                for s in self.line_reviews[lid].segments
                if s.verdict == RELEASE]

    @property
    def returned_segments(self):
        return [s for lid in sorted(self.line_reviews)
                for s in self.line_reviews[lid].segments
                if s.verdict == RETURN]

    @property
    def missing_boundaries(self):
        return [b for lid in sorted(self.line_reviews)
                for b in self.line_reviews[lid].missing]

    def seal(self) -> dict:
        """Archive the signed delivery; the missing-data boundaries are
        sealed as-is, cell for cell, next to the segment verdicts."""
        lines_out = []
        for line_id in sorted(self.line_reviews):
            review = self.line_reviews[line_id]
            lines_out.append({
                "line_id": line_id,
                "segments": [{
                    "segment_id": s.segment_id,
                    "start_index": s.start_index,
                    "end_index": s.end_index,
                    "verdict": s.verdict,
                    "kind": s.kind,
                    "label": s.label,
                    "min_support": s.min_support,
                } for s in review.segments],
            })
        return {
            "delivery": "section-acceptance",
            "lines": lines_out,
            "released_segments": len(self.released_segments),
            "returned_segments": len(self.returned_segments),
            "missing_boundaries": [{
                "line_id": b.line_id,
                "start_index": b.start_index,
                "end_index": b.end_index,
                "cell_indices": list(b.cell_indices),
                "bounds_m": list(b.bounds_m),
                "area_m2": b.area_m2,
                "reason": b.reason,
            } for b in self.missing_boundaries],
        }


# --------------------------------------------------------------------------- #
# Per-point scoring: one path behind both mixed-batch and single-line review
# --------------------------------------------------------------------------- #
def _score_soundings(soundings, model, registry: DeviceRegistry):
    states = []
    for s in soundings:
        profile = registry.get(s.device_id)
        evidence = (
            not profile.is_no_echo(s.raw_depth)
            and profile.is_valid_depth(s.raw_depth)
            and s.signal_fraction() >= MIN_SIGNAL_FRACTION
        )
        if evidence:
            probs = model.score_features(s.features)
            k = max(range(len(CLASSES)), key=lambda j: probs[j])
            states.append(PointState(s.index, True, probs[k], CLASSES[k]))
        else:
            states.append(PointState(s.index, False, None, UNKNOWN))
    return states


def _boundary(line: SectionLine, p0: int, p1: int) -> MissingBoundary:
    snd = line.soundings
    idx = [snd[p].index for p in range(p0, p1 + 1)]
    xs = [snd[p].x_m for p in range(p0, p1 + 1)]
    ys = [snd[p].y_m for p in range(p0, p1 + 1)]
    x0, x1 = min(xs), max(xs) + line.cell_size_m
    y0, y1 = min(ys), max(ys) + line.cell_size_m
    return MissingBoundary(
        line_id=line.line_id,
        start_index=idx[0],
        end_index=idx[-1],
        cell_indices=idx,
        bounds_m=(x0, y0, x1, y1),
        area_m2=(x1 - x0) * (y1 - y0),
        reason="no echo / signal fraction below %.2f" % MIN_SIGNAL_FRACTION,
    )


def _measured_missing(line: SectionLine, states):
    """Contiguous no-evidence runs, measured from the raw records alone."""
    out = []
    start = None
    for pos, st in enumerate(states):
        if st.evidence:
            if start is not None:
                out.append(_boundary(line, start, pos - 1))
                start = None
        elif start is None:
            start = pos
    if start is not None:
        out.append(_boundary(line, start, len(states) - 1))
    return out


def _assemble_line_review(line: SectionLine, states) -> LineReview:
    segments = []
    for seg in line.segments:
        pts = states[seg.start_index:seg.end_index + 1]
        if any(not p.evidence for p in pts):
            segments.append(SegmentReview(
                seg.segment_id, line.line_id, seg.start_index, seg.end_index,
                RETURN, KIND_MISSING, UNKNOWN, None,
                "no-echo stretch: returned for re-survey"))
            continue
        min_support = min(p.support for p in pts)
        label = max(CLASSES, key=lambda c: sum(1 for p in pts if p.label == c))
        if min_support >= MIN_SUPPORT:
            segments.append(SegmentReview(
                seg.segment_id, line.line_id, seg.start_index, seg.end_index,
                RELEASE, KIND_EVIDENCE, label, min_support,
                "released on measured evidence"))
        else:
            segments.append(SegmentReview(
                seg.segment_id, line.line_id, seg.start_index, seg.end_index,
                RETURN, KIND_LOW_SUPPORT, label, min_support,
                "support %.4f below %.2f" % (min_support, MIN_SUPPORT)))
    return LineReview(line.line_id, states, segments,
                      _measured_missing(line, states))


def review_line(line: SectionLine, model, registry: DeviceRegistry) -> LineReview:
    """Single-line review: the reference each mixed-batch point is checked
    against."""
    return _assemble_line_review(line, _score_soundings(
        line.soundings, model, registry))


def review_delivery(lines, model, registry: DeviceRegistry) -> Delivery:
    """Combined review of every section line in one mixed batch, no-echo
    shadowed points included.  Per-point scores are identical to
    :func:`review_line` because both share the single scoring path above."""
    flat = [s for line in lines for s in line.soundings]
    all_states = _score_soundings(flat, model, registry)
    reviews = {}
    pos = 0
    for line in lines:
        n = len(line.soundings)
        reviews[line.line_id] = _assemble_line_review(
            line, all_states[pos:pos + n])
        pos += n
    return Delivery(reviews)


# --------------------------------------------------------------------------- #
# Cross-check against the independent sounding sheets
# --------------------------------------------------------------------------- #
def check_against_sounding_sheet(delivery: Delivery, sheet: dict) -> dict:
    """Segment-by-segment comparison; returned missing intervals must match
    the sheet cell for cell."""
    mismatches = []
    segments_checked = 0
    missing_checked = 0
    for exp_line in sheet["lines"]:
        line_id = exp_line["line_id"]
        review = delivery.line_reviews.get(line_id)
        if review is None:
            mismatches.append("%s: line missing from delivery" % line_id)
            continue
        expected = exp_line["segments"]
        if len(review.segments) != len(expected):
            mismatches.append("%s: segment count %d != sheet %d" % (
                line_id, len(review.segments), len(expected)))
        for act, exp in zip(review.segments, expected):
            segments_checked += 1
            for key in ("segment_id", "start_index", "end_index",
                        "verdict", "kind"):
                if getattr(act, key) != exp[key]:
                    mismatches.append("%s %s: %s %r != sheet %r" % (
                        line_id, exp["segment_id"], key,
                        getattr(act, key), exp[key]))
        exp_missing = exp_line["missing"]
        if len(review.missing) != len(exp_missing):
            mismatches.append("%s: missing interval count %d != sheet %d" % (
                line_id, len(review.missing), len(exp_missing)))
        for b, exp in zip(review.missing, exp_missing):
            missing_checked += 1
            if list(b.cell_indices) != list(exp["cell_indices"]):
                mismatches.append("%s: missing cells %s != sheet %s" % (
                    line_id, b.cell_indices, exp["cell_indices"]))
            if list(b.bounds_m) != list(exp["bounds_m"]):
                mismatches.append("%s: missing bounds %s != sheet %s" % (
                    line_id, list(b.bounds_m), exp["bounds_m"]))
    return {
        "lines_checked": len(sheet["lines"]),
        "segments_checked": segments_checked,
        "missing_checked": missing_checked,
        "all_match": not mismatches,
        "mismatches": mismatches[:25],
    }


# --------------------------------------------------------------------------- #
# Loading the acceptance survey and the independent sounding sheets
# --------------------------------------------------------------------------- #
def load_acceptance_survey(path=ACCEPTANCE_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    cell_size = data["cell_size_m"]
    lines = []
    for raw in data["lines"]:
        soundings = [Sounding(
            point_id=s["point_id"], line_id=raw["line_id"], index=s["index"],
            x_m=s["x_m"], y_m=s["y_m"], raw_depth=s["raw_depth"],
            features=s["features"], device_id=raw["device_id"],
        ) for s in sorted(raw["soundings"], key=lambda r: r["index"])]
        segments = [AgreedSegment(
            segment_id=g["segment_id"], start_index=g["start_index"],
            end_index=g["end_index"]) for g in raw["segments"]]
        lines.append(SectionLine(
            line_id=raw["line_id"], device_id=raw["device_id"],
            along_axis=raw["along_axis"], cell_size_m=cell_size,
            segments=segments, soundings=soundings))
    return lines, cell_size


def load_sounding_sheet(path=SHEET_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Intersection-point collation (acceptance lattice crossings)
# --------------------------------------------------------------------------- #
class IntersectionTables:
    """Per-line lookup arrays mapping a sounding index to its segment
    verdict and measured support."""

    def __init__(self, line_ids, n, inv_cell, extent, verdicts, supports):
        self.line_ids = line_ids
        self.n = n
        self.inv_cell = inv_cell
        self.extent = extent
        self.verdicts = verdicts
        self.supports = supports


def build_intersection_tables(lines, delivery: Delivery) -> IntersectionTables:
    by_id = {l.line_id: l for l in lines}
    line_ids = sorted(delivery.line_reviews)
    unknown = [lid for lid in line_ids if lid not in by_id]
    if unknown:
        raise ValueError("delivery refers to unknown lines: %s" % unknown)
    n, inv_cell, extent, verdicts, supports = [], [], [], [], []
    for lid in line_ids:
        line = by_id[lid]
        review = delivery.line_reviews[lid]
        count = len(line.soundings)
        v = array("b", [0]) * count
        s = array("d", [0.0]) * count
        for seg in review.segments:
            code = 1 if seg.verdict == RELEASE else 0
            for idx in range(seg.start_index, seg.end_index + 1):
                v[idx] = code
        for st in review.points:
            if st.support is not None:
                s[st.index] = st.support
        n.append(count)
        inv_cell.append(1.0 / line.cell_size_m)
        extent.append(count * line.cell_size_m)
        verdicts.append(v)
        supports.append(s)
    return IntersectionTables(line_ids, n, inv_cell, extent, verdicts, supports)


def generate_intersection_points(tables: IntersectionTables, total=800000,
                                 seed=20261212):
    """Deterministic acceptance-lattice crossings: interleaved
    (line_index, along_line_m) pairs, round-robin over the lines."""
    rng = random.Random(seed)
    count = len(tables.line_ids)
    extent = tables.extent
    points = array("d")
    append = points.append
    for k in range(total):
        li = k % count
        append(float(li))
        append(rng.random() * extent[li])
    return points


def _collate(points, tables_pack):
    verdicts, supports, inv_cell, n = tables_pack
    v_out = array("b")
    s_out = array("d")
    v_app = v_out.append
    s_app = s_out.append
    for k in range(0, len(points), 2):
        li = int(points[k])
        i = int(points[k + 1] * inv_cell[li])
        if i >= n[li]:
            i = n[li] - 1
        v_app(verdicts[li][i])
        s_app(supports[li][i])
    return v_out, s_out


def collate_intersections(points, tables: IntersectionTables):
    """In-process reference collation of intersection points."""
    return _collate(points, (tables.verdicts, tables.supports,
                             tables.inv_cell, tables.n))


_POOL_TABLES = None


def _init_collate(payload):
    global _POOL_TABLES
    _POOL_TABLES = payload


def _collate_chunk(chunk):
    return _collate(chunk, _POOL_TABLES)


def collate_intersections_pool(points, tables: IntersectionTables, workers=4,
                               chunks=16):
    """Four-worker collation; every point comes back with its segment
    verdict and measured support.  Spawn is portable; callers must guard
    their own entry point with ``if __name__ == "__main__"``."""
    payload = (tables.verdicts, tables.supports, tables.inv_cell, tables.n)
    step = max(2, (len(points) // (chunks * 2)) * 2)
    slices = [points[i:i + step] for i in range(0, len(points), step)]
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(workers, initializer=_init_collate,
                  initargs=(payload,)) as pool:
        parts = pool.map(_collate_chunk, slices)
    v_all = array("b")
    s_all = array("d")
    for v, s in parts:
        v_all.extend(v)
        s_all.extend(s)
    dt = time.perf_counter() - t0
    stats = {
        "points": len(points) // 2,
        "workers": workers,
        "elapsed_s": round(dt, 4),
        "rate": round(len(points) / 2 / dt, 1),
    }
    return v_all, s_all, stats
