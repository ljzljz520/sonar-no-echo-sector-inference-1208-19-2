"""Survey lines, no-echo sectors, eligibility and batch inference.

A *cell* is one 96x96 sonar footprint on the lakebed grid.  A *sector* is a
contiguous run of cells along a survey line.  Sectors with no returned echo
are masked out: their surviving neighbors still score normally, and the
masked region is left UNKNOWN - never filled with a substrate class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .devices import DeviceRegistry
from .features import extract
from .model import CLASSES

UNKNOWN = "unknown"

# A cell qualifies for the valid bottom map only when the head received a
# real echo (valid depth) AND the image contains enough non-zero returns.
MIN_SIGNAL_FRACTION = 0.50
# Confidence: margin required between best and second-best class probability.
CONFIDENCE_MARGIN = 0.35
# Sliding confidence patches per cell axis (3x3 patches per cell).
PATCH_GRID = 3
PATCH_MIN_SIGNAL = 0.75
PATCH_CONFIDENCE = 0.45


@dataclass
class Cell:
    cell_id: str
    line_id: str
    index: int
    x_m: float
    y_m: float
    raw_depth: float
    pixels: list
    device_id: str
    probs: Optional[list] = None
    label: Optional[str] = None
    eligible: Optional[bool] = None
    reason: str = ""

    def signal_fraction(self) -> float:
        nz = sum(1 for v in self.pixels if v != 0)
        return nz / len(self.pixels)


@dataclass
class Sector:
    sector_id: str
    line_id: str
    start_index: int
    end_index: int  # inclusive
    no_echo: bool

    def contains(self, index: int) -> bool:
        return self.start_index <= index <= self.end_index


@dataclass
class NoEvidenceZone:
    zone_id: str
    line_id: str
    cell_indices: list
    bounds_m: tuple          # (x0, y0, x1, y1)
    area_m2: float
    reason: str = ""


@dataclass
class SurveyLine:
    line_id: str
    device_id: str
    cells: list = field(default_factory=list)
    sectors: list = field(default_factory=list)

    def sector_of(self, index: int):
        for s in self.sectors:
            if s.contains(index):
                return s
        return None


# --------------------------------------------------------------------------- #
# Eligibility
# --------------------------------------------------------------------------- #
def evaluate_eligibility(cell: Cell, registry: DeviceRegistry) -> bool:
    """Decide whether one cell may enter the valid bottom map."""
    profile = registry.get(cell.device_id)
    if profile.is_no_echo(cell.raw_depth):
        cell.eligible = False
        cell.reason = "no-echo sentinel %r on %s" % (cell.raw_depth, cell.device_id)
        return False
    if not profile.is_valid_depth(cell.raw_depth):
        cell.eligible = False
        cell.reason = "depth %r outside valid range on %s" % (cell.raw_depth, cell.device_id)
        return False
    if cell.signal_fraction() < MIN_SIGNAL_FRACTION:
        cell.eligible = False
        cell.reason = "signal fraction %.3f below %.2f" % (
            cell.signal_fraction(), MIN_SIGNAL_FRACTION)
        return False
    cell.eligible = True
    cell.reason = "eligible"
    return True


# --------------------------------------------------------------------------- #
# Inference: one code path for single images and batch survivors
# --------------------------------------------------------------------------- #
def infer_cell(cell: Cell, model) -> Cell:
    if cell.eligible is False:
        # Shadowed/no-echo regions stay unknown; never invent a substrate.
        cell.probs = None
        cell.label = UNKNOWN
        return cell
    cell.probs = model.score_pixels(cell.pixels)
    i = max(range(len(CLASSES)), key=lambda k: cell.probs[k])
    cell.label = CLASSES[i]
    return cell


def infer_single(pixels, model):
    """Inference for one image on its own (the single-image reference)."""
    return model.score_pixels(pixels)


def infer_batch(cells, model, registry: DeviceRegistry):
    """Batch inference with arbitrary empty/no-echo sectors mixed in.

    Returns (eligible_cells, unknown_cells).  Eligible cells carry exactly
    the same probabilities they would get via :func:`infer_single`, because
    both call ``model.score_pixels`` directly.
    """
    eligible, unknown = [], []
    for cell in cells:
        evaluate_eligibility(cell, registry)
        infer_cell(cell, model)
        (eligible if cell.eligible else unknown).append(cell)
    return eligible, unknown


def surviving_score(cells, model, registry):
    """Mean class probability over the surviving (eligible) cells."""
    eligible, _ = infer_batch(cells, model, registry)
    if not eligible:
        return None
    acc = [0.0] * len(CLASSES)
    for cell in eligible:
        for j, p in enumerate(cell.probs):
            acc[j] += p
    return [v / len(eligible) for v in acc]


# --------------------------------------------------------------------------- #
# Confidence regions (sub-cell) and clipping
# --------------------------------------------------------------------------- #
def confidence_patches(cell: Cell, model):
    """Split the cell into a PATCH_GRID x PATCH_GRID lattice and return a
    list of (row, col, confident_label_or_None, probs)."""
    n = 96
    step = n // PATCH_GRID
    out = []
    for pr in range(PATCH_GRID):
        for pc in range(PATCH_GRID):
            patch = []
            for r in range(pr * step, (pr + 1) * step):
                patch.extend(cell.pixels[r * n + pc * step:r * n + (pc + 1) * step])
            nonzero = sum(1 for v in patch if v != 0) / len(patch)
            if nonzero < PATCH_MIN_SIGNAL:
                out.append((pr, pc, None, None))
                continue
            probs = model.score_features(extract(patch))
            order = sorted(range(len(CLASSES)), key=lambda k: probs[k], reverse=True)
            if probs[order[0]] - probs[order[1]] >= PATCH_CONFIDENCE:
                out.append((pr, pc, CLASSES[order[0]], probs))
            else:
                out.append((pr, pc, None, probs))
    return out


def confident_fraction(cell: Cell, model) -> float:
    patches = confidence_patches(cell, model)
    hits = sum(1 for _, _, lab, _ in patches if lab is not None)
    return hits / len(patches)


def clip_no_evidence_zone(line: SurveyLine, registry: DeviceRegistry,
                          cell_size_m: float) -> NoEvidenceZone:
    """Cut the contiguous no-echo run on a line into a physical zone."""
    indices = []
    for cell in line.cells:
        profile = registry.get(cell.device_id)
        if profile.is_no_echo(cell.raw_depth) or cell.signal_fraction() < MIN_SIGNAL_FRACTION:
            indices.append(cell.index)
    if not indices:
        raise ValueError("line %s has no no-evidence run" % line.line_id)
    xs = [line.cells[i].x_m for i in indices]
    ys = [line.cells[i].y_m for i in indices]
    x0, x1 = min(xs), max(xs) + cell_size_m
    y0, y1 = min(ys), max(ys) + cell_size_m
    return NoEvidenceZone(
        zone_id="zone-%s" % line.line_id,
        line_id=line.line_id,
        cell_indices=indices,
        bounds_m=(x0, y0, x1, y1),
        area_m2=(x1 - x0) * (y1 - y0),
        reason="no echo / below signal fraction %.2f" % MIN_SIGNAL_FRACTION,
    )
