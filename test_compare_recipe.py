#!/usr/bin/env python3
"""Unit tests for compare_recipe.py — no PDFs, no goldens, no network.

Run:  python test_compare_recipe.py
"""
import json
import os
import tempfile
import unittest

import compare_recipe as cr


def geo(lines, polylines=None):
    """Minimal plat2json-shaped plan-JSON."""
    return {
        "lines": [list(row) + ["PROPERTY_LINE"] for row in lines],
        "arcs": [],
        "circles": [],
        "texts": [],
        "polylines": polylines or [],
    }


class CompareMetricsTests(unittest.TestCase):
    def test_identical_geometries_do_not_flag(self):
        g = geo([
            (0, 0, 10, 0),
            (10, 0, 10, 10),
            (10, 10, 0, 10),
            (0, 10, 0, 0),
        ])
        report = cr.build_report(g, json.loads(json.dumps(g)))
        self.assertFalse(report["needs_human"])
        self.assertIsNone(report["reason"])
        self.assertEqual(report["primary"], "baseline")
        self.assertEqual(report["metrics"]["recipe_covered_by_baseline"], 1.0)
        self.assertEqual(report["metrics"]["baseline_covered_by_recipe"], 1.0)

    def test_both_empty_do_not_flag(self):
        empty = geo([])
        report = cr.build_report(empty, empty)
        self.assertFalse(report["needs_human"])
        self.assertTrue(report["metrics"]["both_empty"])

    def test_tiny_jitter_inside_tolerance_does_not_flag(self):
        base = geo([(0, 0, 20, 0), (20, 0, 20, 20)])
        # 5 cm shift, well under the 0.50 m match tolerance; bbox / length
        # almost unchanged.
        rec = geo([(0, 0.05, 20, 0.05), (20, 0.05, 20, 20.05)])
        report = cr.build_report(base, rec)
        self.assertFalse(report["needs_human"], report)

    def test_extra_far_panel_is_flagged(self):
        base = geo([(0, 0, 10, 0), (10, 0, 10, 10)])
        rec = geo([
            (0, 0, 10, 0),
            (10, 0, 10, 10),
            (50, 0, 60, 0),   # second station, far from the seed block
            (60, 0, 60, 10),
        ])
        report = cr.build_report(base, rec)
        self.assertTrue(report["needs_human"])
        self.assertEqual(report["reason"], "recipe_baseline_disagree")
        self.assertIn("recipe_not_covered_by_baseline", report["disagree_reasons"])
        self.assertEqual(report["primary"], "baseline")
        self.assertLess(report["metrics"]["recipe_covered_by_baseline"], 0.97)

    def test_lost_baseline_ink_is_flagged(self):
        base = geo([(0, 0, 10, 0), (10, 0, 10, 10), (30, 0, 40, 0)])
        rec = geo([(0, 0, 10, 0), (10, 0, 10, 10)])  # dropped a distant segment
        report = cr.build_report(base, rec)
        self.assertTrue(report["needs_human"])
        self.assertIn("baseline_not_covered_by_recipe", report["disagree_reasons"])

    def test_closed_face_only_in_recipe_is_flagged(self):
        ring = [
            [0, 0], [10, 0], [10, 10], [0, 10], [0, 0], "PROPERTY_LINE",
        ]
        open_line = [[0, 0], [10, 0], "PROPERTY_LINE"]
        base = geo([(0, 0, 10, 0)], polylines=[open_line])
        rec = geo(
            [(0, 0, 10, 0), (10, 0, 10, 10), (10, 10, 0, 10), (0, 10, 0, 0)],
            polylines=[ring],
        )
        # Even if we only looked at faces, the ring is recipe-only. Coverage
        # will also fire; the face field must be populated either way.
        report = cr.build_report(base, rec)
        self.assertGreaterEqual(report["metrics"]["faces_only_in_recipe"], 1)
        self.assertTrue(report["needs_human"])

    def test_trailing_layer_name_on_polyline_is_ignored(self):
        poly = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], "PROPERTY_LINE"]
        faces = cr.closed_polyline_faces(geo([], polylines=[poly]))
        self.assertEqual(len(faces), 1)
        self.assertAlmostEqual(faces[0]["area"], 1.0, places=5)


class OutputContractTests(unittest.TestCase):
    def test_combined_json_keeps_baseline_lines_as_default_primary(self):
        base = geo([(0, 0, 5, 0)])
        rec = geo([(0, 0, 5, 0), (100, 0, 110, 0)])
        report = cr.build_report(base, rec)
        out = cr.apply_report_to_output(base, rec, report)
        self.assertEqual(out["lines"], base["lines"])
        self.assertNotEqual(out["lines"], rec["lines"])
        self.assertEqual(out["report"]["primary"], "baseline")
        self.assertTrue(out["report"]["needs_human"])
        self.assertEqual(out["report"]["reason"], "recipe_baseline_disagree")
        # The recipe's extra segment must not leak into published linework.
        xs = [row[0] for row in out["lines"]] + [row[2] for row in out["lines"]]
        self.assertNotIn(100, xs)

    def test_write_out_roundtrip(self):
        base = geo([(0, 0, 8, 0)])
        rec = geo([(0, 0, 8, 0), (80, 0, 90, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off.json")
            on = os.path.join(tmp, "on.json")
            dest = os.path.join(tmp, "combined.json")
            with open(off, "w") as f: json.dump(base, f)
            with open(on, "w") as f: json.dump(rec, f)
            rc = cr._cli(["--off", off, "--on", on, "--write-out", dest])
            self.assertEqual(rc, 2)  # disagree => exit 2
            with open(dest) as f: combined = json.load(f)
            self.assertEqual(combined["lines"], base["lines"])
            self.assertTrue(combined["report"]["needs_human"])

    def test_agreeing_pair_exits_zero(self):
        g = geo([(0, 0, 3, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off.json")
            on = os.path.join(tmp, "on.json")
            with open(off, "w") as f: json.dump(g, f)
            with open(on, "w") as f: json.dump(g, f)
            rc = cr._cli(["--off", off, "--on", on])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
