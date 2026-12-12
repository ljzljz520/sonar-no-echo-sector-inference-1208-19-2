"""Command-line entry point.

  python3 scripts/run_demo.py survey     # batch inference on both lines
  python3 scripts/run_demo.py samples    # classify all 60 shipped samples
  python3 scripts/run_demo.py calibration
  python3 scripts/run_demo.py window     # GUI (requires tkinter + display)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.model import SonarModel
from sonarlake.devices import DeviceRegistry
from sonarlake.scenario import load_scenario
from sonarlake.survey import infer_batch, clip_no_evidence_zone, UNKNOWN
from sonarlake.calibration import (
    check_cell_classes, check_confidence_regions,
    check_no_evidence_zone_sizes,
)
from sonarlake.ui import build_view_model, annotate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")


def cmd_survey():
    model = SonarModel.load(MODEL_PATH)
    registry = DeviceRegistry.load()
    lines, cell_size, intersection = load_scenario()
    zones = []
    for line in lines:
        eligible, unknown = infer_batch(list(line.cells), model, registry)
        print("== %s (%s) == eligible=%d unknown=%d" % (
            line.line_id, line.device_id, len(eligible), len(unknown)))
        for cell in line.cells:
            probs = "-" if cell.probs is None else ",".join(
                "%.3f" % p for p in cell.probs)
            print("  %s depth=%8.3f label=%-7s probs=[%s] %s" % (
                cell.cell_id, cell.raw_depth, cell.label, probs, cell.reason))
        zones.append(clip_no_evidence_zone(line, registry, cell_size))
    report = check_no_evidence_zone_sizes(zones[0], zones[1])
    print("no-evidence zone scale check:", report)
    view = build_view_model()
    annotate(model, registry, view)
    print("clickable no-echo sectors:",
          [(lid, s.sector_id) for lid, s, _ in view.clickable_sectors])


def cmd_samples():
    model = SonarModel.load(MODEL_PATH)
    results = check_cell_classes(model)
    acc = sum(r["match"] for r in results) / len(results)
    print("whole-cell accuracy on 60 samples: %.3f" % acc)
    for r in results[:5]:
        print(" ", r)


def cmd_calibration():
    model = SonarModel.load(MODEL_PATH)
    classes = check_cell_classes(model)
    regions = check_confidence_regions(model)
    print("whole-cell class check: %d/%d pass" % (
        sum(r["match"] for r in classes), len(classes)))
    print("confidence-region check: %d/%d pass" % (
        sum(r["pass"] for r in regions), len(regions)))


def cmd_window():
    from sonarlake.ui import open_window
    open_window(MODEL_PATH)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "survey"
    {"survey": cmd_survey, "samples": cmd_samples,
     "calibration": cmd_calibration, "window": cmd_window}[cmd]()
