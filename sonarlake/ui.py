"""Lakebed sonar inference window.

Renders both survey lines on a plan-view canvas; no-echo sectors are drawn
with a distinct hatch and can be clicked to inspect them in detail.  In a
headless environment (no tkinter) the same view model is produced without a
window so the interaction logic stays testable.
"""

from __future__ import annotations

import os

from .devices import DeviceRegistry
from .imaging import SIZE
from .model import SonarModel, CLASSES
from .survey import (
    UNKNOWN, infer_batch, confidence_patches, MIN_SIGNAL_FRACTION,
)
from .scenario import load_scenario

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")

CLASS_COLOR = {
    "flat": "#6fa8dc",
    "shoal": "#f6b26b",
    "loss": "#999999",
    UNKNOWN: "#111111",
}
CELL_PX = 22
MARGIN = 40


class SonarViewModel:
    """Headless view model: what the window would draw and which regions
    are clickable."""

    def __init__(self, lines, cell_size_m, intersection):
        self.lines = lines
        self.cell_size_m = cell_size_m
        self.intersection = intersection
        self.clickable_sectors = []   # (line_id, sector, cell_ids)
        self.cell_rects = {}          # cell_id -> (x0, y0, x1, y1)
        self._build()

    def _build(self):
        for line in self.lines:
            ids = [c.cell_id for s in line.sectors if s.no_echo
                   for c in line.cells if s.contains(c.index)]
            for s in line.sectors:
                if s.no_echo:
                    self.clickable_sectors.append((line.line_id, s, ids))
            for c in line.cells:
                col = int(round(c.x_m / self.cell_size_m))
                row = int(round(c.y_m / self.cell_size_m))
                x0 = MARGIN + col * CELL_PX
                y0 = MARGIN + row * CELL_PX
                self.cell_rects[c.cell_id] = (x0, y0, x0 + CELL_PX, y0 + CELL_PX)

    def hit_test(self, px: int, py: int):
        """Return the cell at canvas coordinates, or None."""
        for cell_id, (x0, y0, x1, y1) in self.cell_rects.items():
            if x0 <= px <= x1 and y0 <= py <= y1:
                return cell_id
        return None

    def sector_at(self, px: int, py: int):
        """Return (line_id, sector) when the click lands on a no-echo sector."""
        cell_id = self.hit_test(px, py)
        if cell_id is None:
            return None
        for line_id, sector, ids in self.clickable_sectors:
            if cell_id in ids:
                return line_id, sector
        return None

    def sector_detail(self, line_id: str, sector, registry: DeviceRegistry):
        line = next(l for l in self.lines if l.line_id == line_id)
        rows = []
        for idx in range(sector.start_index, sector.end_index + 1):
            cell = line.cells[idx]
            profile = registry.get(cell.device_id)
            rows.append({
                "cell_id": cell.cell_id,
                "raw_depth": cell.raw_depth,
                "is_sentinel": profile.is_no_echo(cell.raw_depth),
                "signal_fraction": round(cell.signal_fraction(), 4),
                "state": UNKNOWN,
                "eligible": False,
                "reason": cell.reason,
            })
        return rows

    def cell_ascii(self, cell_id: str):
        """Small ASCII rendering of one cell for headless detail views."""
        cell = next(c for l in self.lines for c in l.cells if c.cell_id == cell_id)
        step = SIZE // 24
        glyphs = " .:-=+*#%@"
        out = []
        for r in range(0, SIZE, step):
            line = []
            for c in range(0, SIZE, step):
                v = cell.pixels[r * SIZE + c]
                line.append(glyphs[min(len(glyphs) - 1, v * len(glyphs) // 256)])
            out.append("".join(line))
        return "\n".join(out)


def build_view_model():
    lines, cell_size, intersection = load_scenario()
    return SonarViewModel(lines, cell_size, intersection)


def annotate(model: SonarModel, registry: DeviceRegistry, view: SonarViewModel):
    """Run inference and attach labels/colors to every cell."""
    for line in view.lines:
        infer_batch(line.cells, model, registry)


def open_window(model_path=MODEL_PATH):  # pragma: no cover - GUI path
    try:
        import tkinter as tk
    except ImportError:
        raise RuntimeError(
            "tkinter is not available in this environment; use "
            "SonarViewModel (headless) instead.")
    model = SonarModel.load(model_path)
    registry = DeviceRegistry.load()
    view = build_view_model()
    annotate(model, registry, view)

    span = MARGIN * 2 + 30 * CELL_PX
    root = tk.Tk()
    root.title("Lakebed Sonar Inference Window")
    canvas = tk.Canvas(root, width=span, height=span + 120, bg="#202124")
    canvas.pack()

    for line in view.lines:
        for cell in line.cells:
            x0, y0, x1, y1 = view.cell_rects[cell.cell_id]
            color = CLASS_COLOR[cell.label]
            canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="#333")
        for sector in line.sectors:
            if not sector.no_echo:
                continue
            for idx in range(sector.start_index, sector.end_index + 1):
                cell = line.cells[idx]
                x0, y0, x1, y1 = view.cell_rects[cell.cell_id]
                canvas.create_rectangle(x0, y0, x1, y1, fill="",
                                        outline="#ff4d4d", width=2)
                for k in range(0, CELL_PX, 5):
                    canvas.create_line(x0 + k, y1, x0 + k + 5, y1 - 5,
                                       fill="#ff4d4d")

    detail = tk.Text(root, width=100, height=7, bg="#111", fg="#ddd")
    detail.pack()

    def on_click(event):
        hit = view.sector_at(event.x, event.y)
        detail.delete("1.0", tk.END)
        if hit is None:
            cell_id = view.hit_test(event.x, event.y)
            if cell_id:
                cell = next(c for l in view.lines for c in l.cells
                            if c.cell_id == cell_id)
                detail.insert(tk.END, "%s  label=%s  probs=%s\n%s" % (
                    cell.cell_id, cell.label,
                    None if cell.probs is None
                    else [round(p, 4) for p in cell.probs],
                    cell.reason))
            return
        line_id, sector = hit
        rows = view.sector_detail(line_id, sector, registry)
        detail.insert(tk.END, "NO-ECHO SECTOR %s on %s (kept UNKNOWN)\n" % (
            sector.sector_id, line_id))
        for row in rows:
            detail.insert(tk.END, json_line(row) + "\n")

    canvas.bind("<Button-1>", on_click)
    root.mainloop()


def json_line(row):
    return "  ".join("%s=%s" % (k, v) for k, v in row.items())
