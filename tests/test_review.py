"""Acceptance-review tests: 45 section lines vs the independent sounding
sheets, mixed-batch accuracy, sealed missing boundaries, and the 800k
intersection-point collation deadline."""

import json
import os
import sys
import unittest
from array import array

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sonarlake.model import SonarModel
from sonarlake.devices import DeviceRegistry
from sonarlake.survey import UNKNOWN
from sonarlake.review import (
    KIND_EVIDENCE, KIND_LOW_SUPPORT, KIND_MISSING,
    MIN_SUPPORT, RELEASE, RETURN,
    build_intersection_tables, check_against_sounding_sheet,
    collate_intersections, collate_intersections_pool,
    generate_intersection_points, load_acceptance_survey,
    load_sounding_sheet, review_delivery, review_line,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "data", "model_params.json")
TOL = 0.0002
TIME_LIMIT_S = 1.5


class TestAcceptanceReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SonarModel.load(MODEL_PATH)
        cls.registry = DeviceRegistry.load()
        cls.lines, cls.cell_size = load_acceptance_survey()
        cls.sheet = load_sounding_sheet()
        cls.delivery = review_delivery(cls.lines, cls.model, cls.registry)

    def test_forty_five_lines_both_devices(self):
        self.assertEqual(len(self.lines), 45)
        self.assertEqual(len(self.sheet["lines"]), 45)
        devices = {l.device_id for l in self.lines}
        self.assertEqual(devices, {"SSS-MK2-A", "SSS-LEGACY-B"})

    def test_mixed_batch_matches_single_line(self):
        """No-echo shadowed segments mixed into the batch must not move any
        surviving point's support score vs single-line inference."""
        worst = 0.0
        for line in self.lines:
            solo = review_line(line, self.model, self.registry)
            mixed = self.delivery.line_reviews[line.line_id]
            self.assertEqual(len(mixed.points), len(solo.points))
            for p_mix, p_solo in zip(mixed.points, solo.points):
                self.assertEqual(p_mix.evidence, p_solo.evidence)
                if p_solo.support is None:
                    self.assertIsNone(p_mix.support)
                else:
                    worst = max(worst, abs(p_mix.support - p_solo.support))
        self.assertLessEqual(worst, TOL)

    def test_sheet_crosscheck_all_segments(self):
        """45 lines checked against the independent sounding sheets, segment
        by segment: everything must match."""
        report = check_against_sounding_sheet(self.delivery, self.sheet)
        self.assertEqual(report["lines_checked"], 45)
        expected_segments = sum(len(l["segments"]) for l in self.sheet["lines"])
        self.assertEqual(report["segments_checked"], expected_segments)
        self.assertTrue(report["all_match"], report["mismatches"])

    def test_returned_intervals_exact_per_cell(self):
        """Returned missing intervals: cell for cell identical to the sheet."""
        sheet_missing = {
            l["line_id"]: l["missing"] for l in self.sheet["lines"]
        }
        checked = 0
        for line_id, review in self.delivery.line_reviews.items():
            expected = sheet_missing[line_id]
            self.assertEqual(len(review.missing), len(expected), line_id)
            for boundary, exp in zip(review.missing, expected):
                self.assertEqual(boundary.cell_indices, exp["cell_indices"])
                self.assertEqual(list(boundary.bounds_m), exp["bounds_m"])
                checked += 1
        self.assertGreater(checked, 0)
        self.assertEqual(
            checked, sum(len(l["missing"]) for l in self.sheet["lines"]))

    def test_verdict_rules(self):
        kinds = set()
        for review in self.delivery.line_reviews.values():
            for seg in review.segments:
                kinds.add(seg.kind)
                if seg.kind == KIND_MISSING:
                    self.assertEqual(seg.verdict, RETURN)
                    self.assertIsNone(seg.min_support)
                    self.assertEqual(seg.label, UNKNOWN)
                elif seg.kind == KIND_LOW_SUPPORT:
                    self.assertEqual(seg.verdict, RETURN)
                    self.assertLess(seg.min_support, MIN_SUPPORT)
                else:
                    self.assertEqual(seg.verdict, RELEASE)
                    self.assertGreaterEqual(seg.min_support, MIN_SUPPORT)
                    self.assertEqual(seg.label, "flat")
        # all three decision paths are exercised by the 45-line set
        self.assertEqual(
            kinds, {KIND_EVIDENCE, KIND_MISSING, KIND_LOW_SUPPORT})

    def test_seal_preserves_missing_boundaries(self):
        sealed = self.delivery.seal()
        json.dumps(sealed)  # the archive must stay serializable
        sheet_missing = {
            m["segment_id"]: m
            for l in self.sheet["lines"] for m in l["missing"]
        }
        self.assertEqual(len(sealed["missing_boundaries"]), len(sheet_missing))
        for b in sealed["missing_boundaries"]:
            exp = next(m for l in self.sheet["lines"] for m in l["missing"]
                       if l["line_id"] == b["line_id"]
                       and m["start_index"] == b["start_index"])
            self.assertEqual(b["cell_indices"], exp["cell_indices"])
            self.assertEqual(b["bounds_m"], exp["bounds_m"])
        # sealing is deterministic: a fresh review seals byte-identically
        again = review_delivery(self.lines, self.model, self.registry)
        self.assertEqual(json.dumps(sealed, sort_keys=True),
                         json.dumps(again.seal(), sort_keys=True))


class TestIntersectionCollation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = SonarModel.load(MODEL_PATH)
        registry = DeviceRegistry.load()
        cls.lines, _ = load_acceptance_survey()
        cls.sheet = load_sounding_sheet()
        cls.delivery = review_delivery(cls.lines, model, registry)
        cls.tables = build_intersection_tables(cls.lines, cls.delivery)

    def test_pool_matches_reference_and_deadline(self):
        points = generate_intersection_points(self.tables, total=800000)
        ref_v, ref_s = collate_intersections(points, self.tables)
        v, s, stats = collate_intersections_pool(points, self.tables,
                                                 workers=4)
        self.assertEqual(stats["points"], 800000)
        self.assertLessEqual(stats["elapsed_s"], TIME_LIMIT_S, stats)
        self.assertEqual(v, ref_v)
        self.assertEqual(s, ref_s)

    def test_points_inside_missing_intervals_return(self):
        sheet_by_line = {l["line_id"]: l for l in self.sheet["lines"]}
        line_id = next(lid for lid, l in sheet_by_line.items() if l["missing"])
        line = next(l for l in self.lines if l.line_id == line_id)
        cell = line.cell_size_m
        exp = sheet_by_line[line_id]["missing"][0]
        li = self.tables.line_ids.index(line_id)
        pts = array("d", [float(li), (exp["start_index"] + 0.5) * cell])
        v, s = collate_intersections(pts, self.tables)
        self.assertEqual(v[0], 0)    # returned segment
        self.assertEqual(s[0], 0.0)  # no measured support
        # a released segment on the same line answers with real support
        rel = next(g for g in sheet_by_line[line_id]["segments"]
                   if g["verdict"] == RELEASE)
        pts = array("d", [float(li), (rel["start_index"] + 0.5) * cell])
        v, s = collate_intersections(pts, self.tables)
        self.assertEqual(v[0], 1)
        self.assertGreaterEqual(s[0], MIN_SUPPORT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
