"""Load the intersecting-line survey scenario and rebuild cell imagery with
the same deterministic RNG call order used by scripts/build_data.py."""

from __future__ import annotations

import json
import os
import random

from .imaging import synthesize
from .survey import Cell, Sector, SurveyLine

SCENARIO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "calibration", "survey_scenario.json",
)


def load_scenario(path=SCENARIO_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    cell_size = data["cell_size_m"]
    lines = []
    rng = random.Random(424242)
    for raw_line in data["lines"]:
        line = SurveyLine(
            line_id=raw_line["line_id"],
            device_id=raw_line["device_id"],
        )
        for c in raw_line["cells"]:
            in_loss = any(
                s["no_echo"] and s["start_index"] <= c["index"] <= s["end_index"]
                for s in raw_line["sectors"]
            )
            if in_loss:
                pixels = [0] * (96 * 96)
                for _ in range(12):
                    p = rng.randrange(len(pixels))
                    pixels[p] = rng.randrange(5, 20)
            else:
                if c["index"] == 15:
                    kind = "shoal"
                else:
                    kind = rng.choices(["flat", "shoal", "loss"],
                                       weights=[7, 2, 1])[0]
                    if kind == "loss":
                        kind = "flat"
                pixels = synthesize(kind, rng)
            line.cells.append(Cell(
                cell_id=c["cell_id"], line_id=line.line_id, index=c["index"],
                x_m=c["x_m"], y_m=c["y_m"], raw_depth=c["raw_depth"],
                pixels=pixels, device_id=line.device_id,
            ))
        for s in raw_line["sectors"]:
            line.sectors.append(Sector(
                sector_id=s["sector_id"], line_id=line.line_id,
                start_index=s["start_index"], end_index=s["end_index"],
                no_echo=s["no_echo"],
            ))
        lines.append(line)
    return lines, cell_size, data["intersection"]
