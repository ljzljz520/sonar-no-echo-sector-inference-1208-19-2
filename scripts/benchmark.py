"""Throughput benchmark: two-worker pool over 96x96 images.

Usage: python3 scripts/benchmark.py [images] [workers]
Requirement: >= 120 images/s on a two-core environment.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.pipeline import benchmark

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
PROFILES_PATH = os.path.join(ROOT, "data", "calibration", "device_profiles.json")


def main():
    images = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    eligible, unknown, stats = benchmark(
        MODEL_PATH, PROFILES_PATH, images=images, workers=workers)
    print("images          :", stats["images"])
    print("workers         :", stats["workers"])
    print("elapsed         : %.3f s" % stats["elapsed_s"])
    print("throughput      : %.1f images/s" % stats["throughput"])
    print("eligible/unknown: %d / %d" % (len(eligible), len(unknown)))
    required = 120.0
    print("requirement     : >= %.0f images/s -> %s" % (
        required, "PASS" if stats["throughput"] >= required else "FAIL"))
    return 0 if stats["throughput"] >= required else 1


if __name__ == "__main__":
    raise SystemExit(main())
