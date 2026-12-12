"""Batch inference pipeline on a two-core worker pool.

Each worker scores images with the same :meth:`SonarModel.score_pixels` used
for single-image inference, which is why batch and single results match to
the bit (well inside the 0.0002 tolerance).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time

from .devices import DeviceRegistry
from .model import SonarModel
from .survey import Cell, UNKNOWN, evaluate_eligibility

_WORKER_MODEL = None
_WORKER_REGISTRY = None


def _init_worker(model_path, profiles_path):
    global _WORKER_MODEL, _WORKER_REGISTRY
    _WORKER_MODEL = SonarModel.load(model_path)
    _WORKER_REGISTRY = DeviceRegistry.load(profiles_path)


def _score_one(payload):
    cell_id, line_id, index, x_m, y_m, raw_depth, pixels, device_id = payload
    cell = Cell(cell_id, line_id, index, x_m, y_m, raw_depth, pixels, device_id)
    eligible = evaluate_eligibility(cell, _WORKER_REGISTRY)
    if not eligible:
        return cell_id, None, UNKNOWN, False, cell.reason
    probs = _WORKER_MODEL.score_pixels(pixels)
    from .model import CLASSES
    label = CLASSES[max(range(len(CLASSES)), key=lambda k: probs[k])]
    return cell_id, probs, label, True, cell.reason


def _payloads(cells):
    return [
        (c.cell_id, c.line_id, c.index, c.x_m, c.y_m, c.raw_depth,
         c.pixels, c.device_id)
        for c in cells
    ]


def run_batch(cells, model: SonarModel, registry: DeviceRegistry,
              workers: int = 2):
    """In-process batch inference; mutates and returns the cells."""
    from .survey import infer_batch
    eligible, unknown = infer_batch(cells, model, registry)
    return eligible, unknown


def run_pool(cells, model_path: str, profiles_path: str, workers: int = 2,
             chunksize: int = 16):
    """Two-process pool inference. Returns (eligible_results, unknown_results)
    plus throughput diagnostics."""
    payloads = _payloads(cells)
    # spawn is portable across platforms; callers must guard their own entry
    # point with ``if __name__ == "__main__"``.
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(workers, initializer=_init_worker,
                  initargs=(model_path, profiles_path)) as pool:
        raw = pool.map(_score_one, payloads, chunksize=chunksize)
    dt = time.perf_counter() - t0
    eligible, unknown = [], []
    for cell_id, probs, label, ok, reason in raw:
        record = {"cell_id": cell_id, "probs": probs,
                  "label": label, "eligible": ok, "reason": reason}
        (eligible if ok else unknown).append(record)
    stats = {
        "images": len(payloads),
        "workers": workers,
        "elapsed_s": round(dt, 4),
        "throughput": round(len(payloads) / dt, 1),
    }
    return eligible, unknown, stats


def benchmark(model_path: str, profiles_path: str, images: int = 2000,
              workers: int = 2, seed: int = 9):
    """Throughput benchmark on synthetic 96x96 images."""
    import random
    from .imaging import synthesize
    rng = random.Random(seed)
    cells = []
    for i in range(images):
        kind = ("flat", "shoal", "loss")[i % 3]
        cells.append(Cell(
            cell_id="bench-%05d" % i, line_id="bench", index=i,
            x_m=float(i), y_m=0.0, raw_depth=10.0,
            pixels=synthesize(kind, rng), device_id="SSS-MK2-A",
        ))
    return run_pool(cells, model_path, profiles_path, workers=workers)
