"""Verify pool results are equivalent to in-process inference."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.model import SonarModel
from sonarlake.devices import DeviceRegistry
from sonarlake.scenario import load_scenario
from sonarlake.survey import infer_batch
from sonarlake.ui import build_view_model, annotate
from sonarlake.pipeline import run_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
PROFILES_PATH = os.path.join(ROOT, "data", "calibration", "device_profiles.json")


def main():
    model = SonarModel.load(MODEL_PATH)
    registry = DeviceRegistry.load()

    lines, _, _ = load_scenario()
    l2 = lines[1]
    c = l2.cells[15]
    infer_batch([c], model, registry)
    print("L2-c15 depth", c.raw_depth, "label", c.label, "eligible",
          c.eligible, "| == Mk2 sentinel:",
          c.raw_depth == registry.get("SSS-MK2-A").no_echo_value)

    view = build_view_model()
    annotate(model, registry, view)
    lid, sec, ids = view.clickable_sectors[0]
    detail = view.sector_detail(lid, sec, registry)
    print("sector rows:", len(detail),
          "all unknown:", all(d["state"] == "unknown" for d in detail))
    print(view.cell_ascii(ids[0]).splitlines()[0])

    fresh, _, _ = load_scenario()
    pool_cells = [c for l in fresh for c in l.cells]
    elig, unk, stats = run_pool(pool_cells, MODEL_PATH, PROFILES_PATH, workers=2)

    ref_lines, _, _ = load_scenario()
    ref, refu = infer_batch([c for l in ref_lines for c in l.cells],
                            model, registry)
    pool_map = {r["cell_id"]: r["probs"] for r in elig}
    maxdiff = max(
        abs(a - b) for c in ref for a, b in zip(c.probs, pool_map[c.cell_id]))
    print("pool vs in-process max diff:", maxdiff,
          "| unknown:", len(unk), len(refu), "| throughput:",
          stats["throughput"])


if __name__ == "__main__":
    main()
