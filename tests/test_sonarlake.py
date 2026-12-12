"""End-to-end tests for every hard requirement in the sonar task."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.model import SonarModel, CLASSES
from sonarlake.devices import DeviceRegistry
from sonarlake.imaging import read_png, synthesize, SIZE
from sonarlake.survey import (
    Cell, UNKNOWN, infer_single, surviving_score, infer_batch,
    clip_no_evidence_zone, confident_fraction, MIN_SIGNAL_FRACTION,
)
from sonarlake.scenario import load_scenario
from sonarlake.calibration import (
    check_cell_classes, check_confidence_regions,
    check_no_evidence_zone_sizes, load_field_records,
)
from sonarlake.ui import build_view_model, CLASS_COLOR
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
TOL = 0.0002


class TestSamples(unittest.TestCase):
    def test_three_classes_twenty_each(self):
        for kind in CLASSES:
            d = os.path.join(ROOT, "data", "samples", kind)
            files = [f for f in os.listdir(d) if f.endswith(".png")]
            self.assertEqual(len(files), 20, kind)
            for f in files:
                w, px = read_png(os.path.join(d, f))
                self.assertEqual((w, len(px)), (SIZE, SIZE * SIZE))

    def test_png_roundtrip(self):
        rng = random.Random(1)
        px = [rng.randrange(256) for _ in range(SIZE * SIZE)]
        tmp = os.path.join(ROOT, "data", "calibration", "_rt.png")
        from sonarlake.imaging import write_png
        write_png(tmp, px)
        _, back = read_png(tmp)
        os.remove(tmp)
        self.assertEqual(back, px)


class TestBatchConsistency(unittest.TestCase):
    def setUp(self):
        self.model = SonarModel.load(MODEL_PATH)
        self.registry = DeviceRegistry.load()
        rng = random.Random(11)
        self.cells = []
        for i in range(40):
            kind = "flat" if i % 2 == 0 else "shoal"
            self.cells.append(Cell(
                cell_id="c%02d" % i, line_id="t", index=i,
                x_m=float(i), y_m=0.0, raw_depth=10.0,
                pixels=synthesize(kind, rng), device_id="SSS-MK2-A"))

    def _insert_empty_sector(self, length, start):
        """Replace `length` cells with an all-zero no-echo sector."""
        for i in range(start, start + length):
            self.cells[i].pixels = [0] * (SIZE * SIZE)
            self.cells[i].raw_depth = -10.0  # Mk2 no-echo sentinel

    def test_arbitrary_sector_lengths_within_tolerance(self):
        for length in (1, 2, 5, 7, 13):
            rng = random.Random(11)
            cells = []
            for i in range(40):
                # only fully-signaled classes here; losses live in sectors
                kind = "flat" if i % 2 == 0 else "shoal"
                cells.append(Cell(
                    cell_id="c%02d" % i, line_id="t", index=i,
                    x_m=float(i), y_m=0.0, raw_depth=10.0,
                    pixels=synthesize(kind, rng), device_id="SSS-MK2-A"))
            start = 40 - length - 2
            for i in range(start, start + length):
                cells[i].pixels = [0] * (SIZE * SIZE)
                cells[i].raw_depth = -10.0

            # reference: single-image inference on every survivor
            ref_acc = [0.0] * 3
            survivors = [c for c in cells if c.raw_depth != -10.0]
            for c in survivors:
                p = infer_single(c.pixels, self.model)
                for j in range(3):
                    ref_acc[j] += p[j]
            ref = [v / len(survivors) for v in ref_acc]

            score = surviving_score(cells, self.model, self.registry)
            for a, b in zip(score, ref):
                self.assertLessEqual(abs(a - b), TOL,
                                     "sector length %d diverged" % length)

    def test_batch_and_single_are_bit_identical(self):
        eligible, _ = infer_batch(list(self.cells), self.model, self.registry)
        for cell in eligible:
            solo = infer_single(cell.pixels, self.model)
            self.assertEqual(cell.probs, solo)

    def test_masked_region_stays_unknown(self):
        self._insert_empty_sector(6, 10)
        eligible, unknown = infer_batch(list(self.cells),
                                        self.model, self.registry)
        self.assertEqual(len(unknown), 6)
        for cell in unknown:
            self.assertEqual(cell.label, UNKNOWN)
            self.assertIsNone(cell.probs)
            self.assertFalse(cell.eligible)
        # no unknown label leaks into the surviving score
        score = surviving_score(list(self.cells), self.model, self.registry)
        self.assertAlmostEqual(sum(score), 1.0, places=12)


class TestDeviceAmbiguity(unittest.TestCase):
    def setUp(self):
        self.registry = DeviceRegistry.load()

    def test_same_value_opposite_meaning(self):
        value = -10.0
        self.assertTrue(self.registry.is_no_echo("SSS-MK2-A", value))
        self.assertFalse(self.registry.is_no_echo("SSS-LEGACY-B", value))
        self.assertTrue(self.registry.is_valid_depth("SSS-LEGACY-B", value))
        self.assertFalse(self.registry.is_valid_depth("SSS-MK2-A", value))

    def test_intersection_is_real_shoal_on_both_lines(self):
        lines, _, intersection = load_scenario()
        model = SonarModel.load(MODEL_PATH)
        by_id = {l.line_id: l for l in lines}
        mk2 = by_id["L1"].cells[15]
        legacy = by_id["L2"].cells[15]
        self.assertEqual(mk2.raw_depth, 0.0)
        self.assertEqual(legacy.raw_depth, -10.0)
        self.assertTrue(self.registry.is_valid_depth("SSS-MK2-A", mk2.raw_depth))
        self.assertTrue(self.registry.is_valid_depth("SSS-LEGACY-B", legacy.raw_depth))
        eligible, _ = infer_batch([mk2, legacy], model, self.registry)
        self.assertEqual(len(eligible), 2)
        self.assertTrue(all(c.label == "shoal" for c in eligible))
        self.assertAlmostEqual(mk2.x_m, legacy.x_m)
        self.assertAlmostEqual(mk2.y_m, legacy.y_m)

    def test_no_evidence_zones_same_scale(self):
        lines, cell_size, _ = load_scenario()
        zones = [clip_no_evidence_zone(l, self.registry, cell_size)
                 for l in lines]
        report = check_no_evidence_zone_sizes(zones[0], zones[1])
        self.assertTrue(report["same_scale"], report)
        self.assertEqual(len(zones[0].cell_indices), len(zones[1].cell_indices))


class TestCalibrationChecks(unittest.TestCase):
    def setUp(self):
        self.model = SonarModel.load(MODEL_PATH)

    def test_whole_cell_classes_against_field(self):
        results = check_cell_classes(self.model)
        self.assertEqual(len(results), 60)
        self.assertTrue(all(r["match"] for r in results))

    def test_confidence_regions_checked_separately(self):
        results = check_confidence_regions(self.model)
        self.assertEqual(len(results), 60)
        self.assertTrue(all(r["pass"] for r in results))
        # the two checks must be distinct data products
        classes = check_cell_classes(self.model)
        self.assertNotIn("confident_fraction", classes[0])
        self.assertNotIn("predicted", results[0])

    def test_field_records_cover_all_samples(self):
        recs = load_field_records()
        labels = [r["field_class"] for r in recs]
        for kind in CLASSES:
            self.assertEqual(labels.count(kind), 20)


class TestViewModel(unittest.TestCase):
    def test_sector_click_selection(self):
        view = build_view_model()
        # every no-echo sector is clickable
        self.assertEqual(len(view.clickable_sectors), 2)
        line_id, sector, _ids = view.clickable_sectors[0]
        line = next(l for l in view.lines if l.line_id == line_id)
        cell = line.cells[sector.start_index]
        x0, y0, x1, y1 = view.cell_rects[cell.cell_id]
        hit = view.sector_at((x0 + x1) // 2, (y0 + y1) // 2)
        self.assertIsNotNone(hit)
        registry = DeviceRegistry.load()
        detail = view.sector_detail(hit[0], hit[1], registry)
        self.assertTrue(all(row["state"] == UNKNOWN for row in detail))
        self.assertTrue(all(not row["eligible"] for row in detail))

    def test_normal_cell_is_not_sector(self):
        view = build_view_model()
        line = view.lines[0]
        cell = line.cells[0]  # outside the loss run
        x0, y0, x1, y1 = view.cell_rects[cell.cell_id]
        self.assertIsNone(view.sector_at((x0 + x1) // 2, (y0 + y1) // 2))


class TestThroughput(unittest.TestCase):
    def test_two_worker_pool_meets_120fps(self):
        from sonarlake.pipeline import run_pool
        from sonarlake.imaging import synthesize
        profiles = os.path.join(ROOT, "data", "calibration",
                                "device_profiles.json")
        rng = random.Random(5)
        cells = [
            Cell(cell_id="b%04d" % i, line_id="b", index=i,
                 x_m=float(i), y_m=0.0, raw_depth=10.0,
                 pixels=synthesize(CLASSES[i % 3], rng),
                 device_id="SSS-MK2-A")
            for i in range(480)
        ]
        _elig, _unk, stats = run_pool(cells, MODEL_PATH, profiles, workers=2)
        self.assertGreaterEqual(stats["throughput"], 120.0, stats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
