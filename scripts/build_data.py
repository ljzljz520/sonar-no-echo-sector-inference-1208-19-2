"""Build all shipped data: 60 sonar samples, fitted model, field
calibration records and the two intersecting survey-line scenario.

Run once at provisioning time; deterministic seeds make it reproducible.
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake import imaging
from sonarlake.features import extract
from sonarlake.model import SonarModel, CLASSES
from sonarlake.imaging import synthesize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DIR = os.path.join(ROOT, "data", "samples")
CALIB_DIR = os.path.join(ROOT, "data", "calibration")
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
SCENARIO_PATH = os.path.join(CALIB_DIR, "survey_scenario.json")

PER_CLASS = 20
CELL_SIZE_M = 2.0
LINE_LEN = 30          # cells per line
INTERSECT = 15         # index of the crossing cell on each line
LOSS_RUN = (18, 24)    # Mk2 line: contiguous no-echo sector (7 cells)
LEGACY_RUN = (4, 10)   # legacy line: contiguous no-echo sector (7 cells)


def build_samples_and_model():
    rng = random.Random(20260818)
    rows = []
    manifest = []
    for kind in CLASSES:
        out_dir = os.path.join(SAMPLE_DIR, kind)
        os.makedirs(out_dir, exist_ok=True)
        for k in range(PER_CLASS):
            pixels = synthesize(kind, rng)
            name = "%s_%02d.png" % (kind, k)
            imaging.write_png(os.path.join(out_dir, name), pixels)
            rows.append((kind, extract(pixels)))
            manifest.append({"file": "samples/%s/%s" % (kind, name), "label": kind})
    model = SonarModel.train(rows)
    model.save(MODEL_PATH)
    with open(os.path.join(CALIB_DIR, "sample_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"per_class": PER_CLASS, "samples": manifest}, fh, indent=1)

    # Field calibration records: ground-truth whole-cell classes plus the
    # confidence-region requirement per cell.
    records = []
    rng2 = random.Random(77)
    for entry in manifest:
        pixels = imaging.read_png(os.path.join(ROOT, "data", entry["file"]))[1]
        probs = model.score_pixels(pixels)
        ordered = sorted(probs, reverse=True)
        records.append({
            "file": entry["file"],
            "field_class": entry["label"],
            "required_min_confident_patch_fraction": 0.6
            if entry["label"] != "loss" else 0.0,
            "expected_margin": round(ordered[0] - ordered[1], 4),
        })
    with open(os.path.join(CALIB_DIR, "field_calibration.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"records": records}, fh, indent=1)
    return model


def build_scenario(model):
    rng = random.Random(424242)
    lines = []

    def make_line(line_id, device_id, loss_run, along_axis):
        cells = []
        for i in range(LINE_LEN):
            in_loss = loss_run[0] <= i <= loss_run[1]
            if in_loss:
                pixels = [0] * (96 * 96)
                # a couple of faint speckles so it is not a perfectly flat file
                for _ in range(12):
                    p = rng.randrange(len(pixels))
                    pixels[p] = rng.randrange(5, 20)
                depth = -10.0 if device_id == "SSS-MK2-A" else -999.0
                true_kind = "loss"
            else:
                if i == INTERSECT:
                    true_kind = "shoal"
                else:
                    true_kind = rng.choices(
                        ["flat", "shoal", "loss"], weights=[7, 2, 1])[0]
                    if true_kind == "loss":
                        true_kind = "flat"  # isolated losses live only in sectors
                pixels = synthesize(true_kind, rng)
                if i == INTERSECT:
                    depth = 0.0  # true shoal crest at the crossing
                elif along_axis == "x":
                    # crossing (index 15) sits at a true 0 m shoal crest
                    depth = round(8.0 * abs(i - INTERSECT) / INTERSECT
                                  + rng.uniform(-0.05, 0.05), 3)
                else:
                    depth = round(8.0 * abs(i - INTERSECT) / INTERSECT
                                  + rng.uniform(-0.05, 0.05), 3)
                if device_id == "SSS-LEGACY-B":
                    depth = round(depth - 10.0, 3)  # offset datum
            if along_axis == "x":
                x, y = i * CELL_SIZE_M, INTERSECT * CELL_SIZE_M
            else:
                x, y = INTERSECT * CELL_SIZE_M, i * CELL_SIZE_M
            cells.append({
                "cell_id": "%s-c%02d" % (line_id, i),
                "index": i,
                "x_m": x, "y_m": y,
                "raw_depth": depth,
                "true_class": true_kind,
                "pixels": pixels,
            })
        sectors = [{
            "sector_id": "sec-%s-loss" % line_id,
            "start_index": loss_run[0],
            "end_index": loss_run[1],
            "no_echo": True,
        }]
        return {"line_id": line_id, "device_id": device_id,
                "along_axis": along_axis, "cells": cells, "sectors": sectors}

    lines.append(make_line("L1", "SSS-MK2-A", LOSS_RUN, "x"))
    lines.append(make_line("L2", "SSS-LEGACY-B", LEGACY_RUN, "y"))
    scenario = {
        "cell_size_m": CELL_SIZE_M,
        "intersection": {"x_m": INTERSECT * CELL_SIZE_M,
                         "y_m": INTERSECT * CELL_SIZE_M,
                         "true_class": "shoal"},
        "lines": lines,
        "note": "L1 Mk2 no-echo sentinel -10.0; L2 legacy offset datum reads "
                "-10.0 as a real shoal depth at the intersection.",
    }
    # pixels are rebuilt deterministically at load time, so do not bloat JSON
    serializable = json.loads(json.dumps(scenario))
    for line in serializable["lines"]:
        for c in line["cells"]:
            c["pixels"] = "<rebuilt:%s:%d>" % (c["true_class"], c["index"])
    with open(SCENARIO_PATH, "w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=1)


def main():
    model = build_samples_and_model()
    build_scenario(model)
    print("built 3x%d samples, model at %s" % (PER_CLASS, MODEL_PATH))
    print("scenario at %s" % SCENARIO_PATH)


if __name__ == "__main__":
    main()
