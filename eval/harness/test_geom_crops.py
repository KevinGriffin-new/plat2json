#!/usr/bin/env python3
"""Unit tests for geom_crops validators, deskew, and tight face crops. No VLM."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_crops as GC


class TestValidators(unittest.TestCase):
    def test_bearing_ok(self):
        for s in [
            "N 12°34'56\" E",
            "S00°00'00\"W",
            "N 45 30 15 W",
            "N12-34-56E",
            "s 89°59'59\" e",
        ]:
            self.assertTrue(GC.validate_bearing(s), s)

    def test_bearing_bad(self):
        for s in ["", "156° 48' 05\"", "N 12", "hello", "LOT 12"]:
            self.assertFalse(GC.validate_bearing(s), s)

    def test_distance_ok(self):
        for s in ["23.76", "265.54", "80.00'", "12.5 ft"]:
            self.assertTrue(GC.validate_distance(s), s)

    def test_distance_bad(self):
        # Integers with no decimal are typically sheet/plan numbers, not distances.
        for s in ["", "LOT 12", "N 12°00'00\" E", "482", "12"]:
            self.assertFalse(GC.validate_distance(s), s)

    def test_curve_ok(self):
        self.assertTrue(GC.validate_curve("R=50.00 L=25.00"))
        self.assertTrue(GC.validate_curve("DELTA 12°30'"))

    def test_weak_course(self):
        self.assertTrue(GC.is_weak_course_read([]))
        self.assertTrue(GC.is_weak_course_read([{"raw": "hello", "kind": "bearing"}]))
        self.assertFalse(GC.is_weak_course_read(
            [{"raw": "N 12°34'56\" E", "kind": "bearing"}]))

    def test_weak_lot(self):
        self.assertTrue(GC.is_weak_lot_read({}))
        self.assertTrue(GC.is_weak_lot_read({"lot": None, "printed": None}))
        self.assertFalse(GC.is_weak_lot_read({"lot": "LOT 12"}))
        self.assertFalse(GC.is_weak_lot_read({"printed": 252.0}))


class TestGeometry(unittest.TestCase):
    def test_plan_xy_roundtrip_origin(self):
        # y_m = (h_pt - y_pt) * s; x_m = x_pt * s. A point at top-left of a
        # 72-pt page at 72 dpi and scale 1000 maps to (0, page_h * s) in metres
        # and back to (0, 0) in pixels.
        page_h_pt, dpi, scale = 72.0, 72, 1000.0
        s = GC.pt2m(scale)
        x_m, y_m = 0.0, page_h_pt * s
        px, py = GC.plan_xy_to_px(x_m, y_m, page_h_pt, dpi, scale)
        self.assertAlmostEqual(px, 0.0, places=6)
        self.assertAlmostEqual(py, 0.0, places=6)

    def test_longest_edge_angle(self):
        ring = [(0, 0), (10, 0), (10, 1), (0, 1), (0, 0)]
        self.assertAlmostEqual(GC.longest_edge_angle_deg(ring), 0.0, places=5)

    def test_dominant_line_angle(self):
        segs = [((0, 0), (10, 0), 10.0), ((0, 0), (1, 1), 1.4)]
        self.assertAlmostEqual(GC.dominant_line_angle_deg(segs), 0.0, places=5)

    def test_rotation_variants_include_deskew(self):
        img = np.full((20, 30), 255, dtype=np.uint8)
        tags = [t for t, _ in GC.rotation_variants(img, 30.0)]
        self.assertIn("orig", tags)
        self.assertIn("deskew", tags)
        self.assertGreaterEqual(len(tags), 4)

    def test_tight_face_crop_masks_outside(self):
        img = np.zeros((80, 80), dtype=np.uint8)  # black page
        # A 20x20 square in the middle.
        ring = [(30, 30), (50, 30), (50, 50), (30, 50), (30, 30)]
        crop, box = GC.tight_face_crop(img, ring, min_pad_px=8, max_pad_px=8,
                                       pad_frac=0)
        self.assertIsNotNone(crop)
        x0, y0, x1, y1 = box
        self.assertEqual((x0, y0, x1, y1), (22, 22, 58, 58))
        # Interior of the face (black) stays black; outside the dilated ring is white.
        # Local coords: ring starts at (30-22, 30-22) = (8, 8).
        self.assertEqual(int(crop[18, 18]), 0)
        self.assertEqual(int(crop[1, 1]), 255)

    def test_rotate_preserves_dtype(self):
        img = np.full((10, 12), 200, dtype=np.uint8)
        rot = GC.rotate_array(img, 90)
        self.assertEqual(rot.dtype, np.uint8)
        self.assertGreaterEqual(rot.shape[0], 10)


if __name__ == "__main__":
    unittest.main()
