#!/usr/bin/env python3
"""Unit tests for compare_recipe.py / selfcheck.py — no PDFs, no goldens, no network.

Run:  python test_compare_recipe.py
"""
import json
import os
import tempfile
import unittest

import compare_recipe as cr
import selfcheck as sc


def geo(lines, polylines=None):
    """Minimal plat2json-shaped plan-JSON."""
    return {
        "lines": [list(row) + ["PROPERTY_LINE"] for row in lines],
        "arcs": [],
        "circles": [],
        "texts": [],
        "polylines": polylines or [],
    }


def word(text, x, y, w=2.0, h=8.0):
    """A synthetic PDF word already in plan metres (north-up)."""
    return {
        "text": text,
        "x": x, "y": y,
        "x0": x - w / 2, "x1": x + w / 2,
        "y0": y - h / 2, "y1": y + h / 2,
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
        self.assertEqual(report["selfcheck"]["why"], ["geometries_agree"])

    def test_both_empty_do_not_flag(self):
        empty = geo([])
        report = cr.build_report(empty, empty)
        self.assertFalse(report["needs_human"])
        self.assertTrue(report["metrics"]["both_empty"])

    def test_tiny_jitter_inside_tolerance_does_not_flag(self):
        base = geo([(0, 0, 20, 0), (20, 0, 20, 20)])
        rec = geo([(0, 0.05, 20, 0.05), (20, 0.05, 20, 20.05)])
        report = cr.build_report(base, rec)
        self.assertFalse(report["needs_human"], report)

    def test_extra_far_panel_is_published_as_baseline(self):
        # A second, disconnected rectangle is an other-panel: isolated,
        # no core-closure. Self-check should pick baseline and not flag.
        base = geo([(0, 0, 10, 0), (10, 0, 10, 10), (10, 10, 0, 10), (0, 10, 0, 0)])
        rec = geo([
            (0, 0, 10, 0), (10, 0, 10, 10), (10, 10, 0, 10), (0, 10, 0, 0),
            (50, 0, 60, 0), (60, 0, 60, 10), (60, 10, 50, 10), (50, 10, 50, 0),
        ])
        report = cr.build_report(base, rec)
        self.assertEqual(report["primary"], "baseline")
        self.assertFalse(report["needs_human"], report["selfcheck"])
        self.assertGreaterEqual(report["selfcheck"]["features"]["frac_added_isolated"], 0.5)
        out = cr.apply_report_to_output(base, rec, report)
        self.assertEqual(out["lines"], base["lines"])

    def test_lost_baseline_ink_disagrees(self):
        base = geo([(0, 0, 10, 0), (10, 0, 10, 10), (30, 0, 40, 0)])
        rec = geo([(0, 0, 10, 0), (10, 0, 10, 10)])
        report = cr.build_report(base, rec)
        self.assertIn("baseline_not_covered_by_recipe", report["disagree_reasons"])
        # Shrink with no added ink: cannot auto-pick recipe; flag and keep baseline.
        self.assertEqual(report["primary"], "baseline")
        self.assertTrue(report["needs_human"])

    def test_closing_an_open_u_picks_recipe(self):
        # Open U, recipe adds the cap — 482-style gap close, no matchline/title.
        base = geo([(0, 0, 10, 0), (0, 0, 0, 10), (10, 0, 10, 10)])
        rec = geo([(0, 0, 10, 0), (0, 0, 0, 10), (10, 0, 10, 10), (0, 10, 10, 10)])
        report = cr.build_report(base, rec)
        self.assertEqual(report["primary"], "recipe", report["selfcheck"])
        self.assertFalse(report["needs_human"], report["selfcheck"])
        self.assertGreaterEqual(report["selfcheck"]["features"]["cycle_gain_core"], 1)
        out = cr.apply_report_to_output(base, rec, report)
        self.assertEqual(len(out["lines"]), len(rec["lines"]))

    def test_trailing_layer_name_on_polyline_is_ignored(self):
        poly = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], "PROPERTY_LINE"]
        faces = cr.closed_polyline_faces(geo([], polylines=[poly]))
        self.assertEqual(len(faces), 1)
        self.assertAlmostEqual(faces[0]["area"], 1.0, places=5)


class SelfcheckFeatureTests(unittest.TestCase):
    def test_added_ink_past_matchline_picks_baseline(self):
        base = geo([(0, 0, 10, 0), (10, 0, 10, 10), (0, 0, 0, 10), (0, 10, 10, 10)])
        rec = geo([
            (0, 0, 10, 0), (10, 0, 10, 10), (0, 0, 0, 10), (0, 10, 10, 10),
            # continuation past a vertical matchline at x=15
            (20, 0, 30, 0), (30, 0, 30, 10), (20, 10, 30, 10), (20, 0, 20, 10),
            # a short connector so the added ink is attached (not isolated)
            (10, 5, 20, 5),
        ])
        words = [word("MATCHLINE", x=15.0, y=5.0, w=1.0, h=10.0)]
        feats = sc.selfcheck_features(base, rec, words=words)
        self.assertGreaterEqual(feats["frac_added_beyond_matchline"], 0.50, feats)
        primary, needs, why, conf = sc.decide_primary(feats, disagreed=True)
        self.assertEqual(primary, "baseline")
        self.assertFalse(needs, why)
        self.assertEqual(conf, "high")

    def test_decide_title_in_added_is_left_for_a_human(self):
        feats = {
            "n_added": 40,
            "frac_added_connected": 0.9,
            "frac_added_isolated": 0.1,
            "cycle_gain_core": 10,
            "cycle_gain_isolated": 0,
            "n_dangler_pairs_closed": 2,
            "frac_added_beyond_matchline": 0.0,
            "has_matchline_text": False,
            "has_title_text": True,
            "has_matchline_geometry": False,
            "n_label_hits_added": 8,
            "frac_added_near_label": 0.4,
        }
        primary, needs, why, conf = sc.decide_primary(feats, disagreed=True)
        self.assertEqual(primary, "baseline")
        self.assertTrue(needs)
        self.assertEqual(conf, "low")
        self.assertTrue(any("title" in w for w in why))

    def test_decide_agreeing_geometries_stay_baseline(self):
        primary, needs, why, conf = sc.decide_primary({}, disagreed=False)
        self.assertEqual(primary, "baseline")
        self.assertFalse(needs)
        self.assertEqual(why, ["geometries_agree"])


class OutputContractTests(unittest.TestCase):
    def test_combined_json_uses_chosen_primary(self):
        base = geo([(0, 0, 5, 0)])
        rec = geo([(0, 0, 5, 0), (100, 0, 110, 0)])
        report = cr.build_report(base, rec)
        out = cr.apply_report_to_output(base, rec, report)
        # Far added segment is isolated; primary is baseline.
        self.assertEqual(out["report"]["primary"], "baseline")
        self.assertEqual(out["lines"], base["lines"])
        self.assertIn("selfcheck", out["report"])

    def test_write_out_roundtrip(self):
        base = geo([(0, 0, 8, 0)])
        rec = geo([(0, 0, 8, 0), (80, 0, 90, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off.json")
            on = os.path.join(tmp, "on.json")
            dest = os.path.join(tmp, "combined.json")
            with open(off, "w") as f:
                json.dump(base, f)
            with open(on, "w") as f:
                json.dump(rec, f)
            rc = cr._cli(["--off", off, "--on", on, "--write-out", dest])
            # Isolated extra segment => auto baseline, no flag, exit 0.
            self.assertEqual(rc, 0)
            with open(dest) as f:
                combined = json.load(f)
            self.assertEqual(combined["lines"], base["lines"])
            self.assertFalse(combined["report"]["needs_human"])
            self.assertEqual(combined["report"]["primary"], "baseline")

    def test_agreeing_pair_exits_zero(self):
        g = geo([(0, 0, 3, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off.json")
            on = os.path.join(tmp, "on.json")
            with open(off, "w") as f:
                json.dump(g, f)
            with open(on, "w") as f:
                json.dump(g, f)
            rc = cr._cli(["--off", off, "--on", on])
            self.assertEqual(rc, 0)

    def test_recipe_primary_writes_recipe_lines(self):
        base = geo([(0, 0, 10, 0), (0, 0, 0, 10), (10, 0, 10, 10)])
        rec = geo([(0, 0, 10, 0), (0, 0, 0, 10), (10, 0, 10, 10), (0, 10, 10, 10)])
        report = cr.build_report(base, rec)
        self.assertEqual(report["primary"], "recipe")
        out = cr.apply_report_to_output(base, rec, report)
        self.assertEqual(out["lines"], rec["lines"])


if __name__ == "__main__":
    unittest.main()
