"""Intersection-point collation benchmark for the acceptance review.

Usage: python3 scripts/review_benchmark.py [points] [workers]
Requirement: 800,000 intersection points fully collated in <= 1.5 s on a
four-core worker pool.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.devices import DeviceRegistry
from sonarlake.model import SonarModel
from sonarlake.review import (
    build_intersection_tables, collate_intersections_pool,
    generate_intersection_points, load_acceptance_survey, review_delivery,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")

REQUIRED_S = 1.5


def main():
    points = int(sys.argv[1]) if len(sys.argv) > 1 else 800000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    model = SonarModel.load(MODEL_PATH)
    registry = DeviceRegistry.load()
    lines, _ = load_acceptance_survey()
    delivery = review_delivery(lines, model, registry)
    tables = build_intersection_tables(lines, delivery)
    pts = generate_intersection_points(tables, total=points)
    verdicts, _supports, stats = collate_intersections_pool(
        pts, tables, workers=workers)
    returned = sum(1 for code in verdicts if code == 0)
    print("points          :", stats["points"])
    print("workers         :", stats["workers"])
    print("elapsed         : %.3f s" % stats["elapsed_s"])
    print("rate            : %.0f points/s" % stats["rate"])
    print("release/return  : %d / %d" % (stats["points"] - returned, returned))
    ok = stats["elapsed_s"] <= REQUIRED_S
    print("requirement     : <= %.2f s -> %s" % (
        REQUIRED_S, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
