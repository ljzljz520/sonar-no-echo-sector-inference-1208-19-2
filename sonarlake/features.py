"""Hand-crafted features for a square grayscale sonar image."""

from __future__ import annotations

SIZE = 96


def extract(pixels) -> list:
    """Return the feature vector for a flat square pixel list."""
    n = int(len(pixels) ** 0.5)
    h = n // 2
    total = 0
    zeros = 0
    bright = 0
    quad = [0, 0, 0, 0]
    edge = 0
    edge_count = 0
    for r in range(n):
        row_start = r * n
        up = r < h
        for c in range(n):
            v = pixels[row_start + c]
            total += v
            if v == 0:
                zeros += 1
            elif v > 200:
                bright += 1
            quad[(0 if up else 2) + (0 if c < h else 1)] += v
        row = pixels[row_start:row_start + n]
        for c in range(0, n - 1, 2):
            edge += abs(row[c + 1] - row[c])
            edge_count += 1
    cell_count = n * n
    return [
        total / cell_count,          # 0 mean backscatter
        zeros / cell_count,          # 1 no-echo fraction
        bright / cell_count,         # 2 strong-return fraction
        edge / edge_count,           # 3 texture / relief
        quad[0] / (h * h),           # 4-7 quadrant means
        quad[1] / (h * h),
        quad[2] / (h * h),
        quad[3] / (h * h),
    ]


FEATURE_NAMES = (
    "mean", "zero_fraction", "bright_fraction", "edge",
    "q_tl", "q_tr", "q_bl", "q_br",
)
