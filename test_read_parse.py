#!/usr/bin/env python3
"""Tests for read_parse (bearing/distance split, fragment removal) and the
way cogo_assemble.collect_courses uses it.  Stdlib unittest, no network."""
import unittest

import cogo_assemble
import read_parse as rp
from read_parse import split_bearing_distance as split


def _az(raw):
    return cogo_assemble.score_run.dms(raw)


class SplitTests(unittest.TestCase):
    def test_degree_glyph_with_embedded_feet_distance(self):
        b, d = split('N37° 35\' 20"E 140.24\'')
        self.assertEqual(d, "140.24'")
        self.assertAlmostEqual(_az(b), 37 + 35 / 60 + 20 / 3600, places=4)
        self.assertNotIn("140", b)

    def test_comma_separator_and_bare_integer_distance(self):
        b, d = split('S 89°41\'50" E, 637')
        self.assertEqual(d, "637")
        self.assertAlmostEqual(_az(b), 180 - (89 + 41 / 60 + 50 / 3600), places=4)

    def test_distance_with_thousands_separator(self):
        b, d = split('N 12°00\'00" W 1,234.56\'')
        self.assertEqual(d, "1,234.56'")
        self.assertIsNotNone(_az(b))

    def test_dash_dms_like_d74(self):
        for raw in ("N 37-35-20 E 140.24", "N37-35-20E 140.24'", "N 37–35–20 E, 140.24"):
            b, d = split(raw)
            self.assertAlmostEqual(_az(b), 37 + 35 / 60 + 20 / 3600, places=4, msg=raw)
            self.assertAlmostEqual(float(d.strip("'")), 140.24, msg=raw)

    def test_dash_dms_without_distance(self):
        b, d = split("S 89-41-50 W")
        self.assertIsNone(d)
        self.assertAlmostEqual(_az(b), 180 + 89 + 41 / 60 + 50 / 3600, places=4)

    def test_missing_seconds(self):
        for raw, want in (("N 49°14'E", 49 + 14 / 60), ("N 37-35 E", 37 + 35 / 60),
                          ("N 00°04'", 4 / 60)):
            b, d = split(raw)
            self.assertIsNone(d, raw)
            self.assertAlmostEqual(_az(b), want, places=4, msg=raw)

    def test_question_mark_for_illegible_marks(self):
        b, d = split("N00?04?46?W 131.86'")
        self.assertEqual(d, "131.86'")
        self.assertAlmostEqual(_az(b), 360 - (4 / 60 + 46 / 3600), places=4)

    def test_apostrophe_as_degree_kept_for_legacy_reads(self):
        b, d = split("N 04'24'25\"E")
        self.assertIsNotNone(b)
        self.assertAlmostEqual(_az(b), 4 + 24 / 60 + 25 / 3600, places=4)

    def test_plain_distance_and_feet_marks(self):
        self.assertEqual(split("98.76'"), (None, "98.76'"))
        self.assertEqual(split("98.76"), (None, "98.76"))
        self.assertEqual(split("98.76 ft"), (None, "98.76 ft"))

    def test_bearing_only(self):
        b, d = split('S 52°25\'31" E')
        self.assertIsNone(d)
        self.assertIsNotNone(b)

    def test_truncated_reads_are_fragments_not_bearings(self):
        self.assertEqual(split("N52° 2"), (None, None))
        self.assertEqual(split('04\'51" W'), (None, None))
        self.assertEqual(split("21.31°"), (None, None))
        self.assertEqual(split("17°E 124.97'"), (None, "124.97"))

    def test_cut_bearing_still_yields_its_complete_distance(self):
        self.assertEqual(split("0° E, 637.09'"), (None, "637.09"))
        self.assertEqual(split('04\'51" W, 628.59\''), (None, "628.59"))

    def test_zero_and_stationing_are_not_distances(self):
        self.assertEqual(split("00.00", "distance"), (None, None))
        for st in ("+65.00", "10+00.00", "-21.84", "28+64.35"):
            self.assertEqual(split(st, "distance"), (None, None), st)

    def test_leading_zero_tail_is_dropped_only_when_the_whole_read_exists(self):
        self.assertEqual(split("07.50'", "distance"), (None, "07.50'"))
        self.assertTrue(rp.distance_is_fragment("07.50'", "407.50'"))

    def test_approximate_and_trailing_period(self):
        self.assertEqual(split("±37.06", "distance"), (None, "±37.06"))
        self.assertEqual(split("120.76.", "distance"), (None, "120.76."))

    def test_label_prefixes_on_bearings(self):
        for raw in ('BRG=S34°05\'07"E', 'CHD BRG=S 54°39\'53" E', '(M) S45°03\'30"W'):
            b, d = split(raw)
            self.assertIsNotNone(b, raw)
            self.assertIsNone(d, raw)
        b, d = split('(M) S89°56\'31"W 288.83\'')
        self.assertIsNotNone(b)
        self.assertEqual(d, "288.83'")

    def test_degrees_only_quadrant_is_a_bearing(self):
        b, d = split("N 45° E")
        self.assertIsNotNone(b)
        self.assertIsNone(d)
        self.assertEqual(rp.bearing_parts(b), ("N", 45, None, None, "E"))
        pc = cogo_assemble.collect_courses({}, {"e_5_w0": [{"raw": "N 45° E", "kind": "bearing"}]}, 1100.0, 200.0)
        self.assertEqual(len(pc[5]["b"]), 1)
        self.assertEqual(cogo_assemble.ew_hints(pc), {("N", 45, None, None): "E"})

    def test_bare_number_tagged_bearing_is_not_rescued(self):
        self.assertEqual(split("47.18'", "bearing"), (None, None))
        self.assertEqual(split("47.18'", "distance"), (None, "47.18'"))

    def test_word_prefixed_distance_tag_keeps_legacy_reading(self):
        self.assertEqual(split("Length: 215.11'", "distance"), (None, "Length: 215.11'"))
        self.assertEqual(split("East 237.16", "distance"), (None, "East 237.16"))
        # ...but only when the VLM tagged it a distance and it is not DMS-like
        self.assertEqual(split("Length: 215.11'", "bearing"), (None, None))
        self.assertEqual(split('04\'51" W', "distance"), (None, None))

    def test_junk_after_bearing_is_not_a_distance(self):
        b, d = split('S48°16\'14"E 70°±')
        self.assertIsNotNone(b)
        self.assertIsNone(d)


class FragmentTests(unittest.TestCase):
    def test_distance_prefix_and_suffix_fragments(self):
        self.assertTrue(rp.distance_is_fragment("637", "637.09'"))
        self.assertTrue(rp.distance_is_fragment("62", "628.59'"))
        self.assertTrue(rp.distance_is_fragment("7.09'", "637.09'"))
        self.assertFalse(rp.distance_is_fragment("637.09", "637.09"))
        self.assertFalse(rp.distance_is_fragment("350.00", "628.59"))

    def test_bearing_fragments(self):
        full = 'N 00°04\'51" W'
        self.assertTrue(rp.bearing_is_fragment("N 00°04'", full))
        self.assertTrue(rp.bearing_is_fragment("N 00°04'5", full))
        self.assertTrue(rp.bearing_is_fragment('N 00°04\'51"', full))      # E/W dropped
        self.assertFalse(rp.bearing_is_fragment(full, full))
        self.assertFalse(rp.bearing_is_fragment("N 00°05'", full))         # different minutes
        self.assertFalse(rp.bearing_is_fragment('S 00°04\'51" W', full))   # different quadrant

    def test_drop_fragments_respects_window_distance(self):
        items = [(0.0, "637", 637.0), (900.0, "637.09'", 637.09), (5000.0, "62", 62.0)]
        kept = rp.drop_fragments(items, rp.distance_is_fragment, stride_tol=900.0)
        self.assertEqual([r for _, r, _ in kept], ["637.09'", "62"])


class CollectCoursesTests(unittest.TestCase):
    """collect_courses on edge-crop reads: names are '<crop>_<edge>_w<window>'."""
    W, OV = 1100.0, 200.0

    def _collect(self, reads):
        return cogo_assemble.collect_courses({}, reads, self.W, self.OV)

    def test_embedded_distance_reaches_the_distance_list(self):
        pc = self._collect({"e_7_w0": [{"raw": 'N37° 35\' 20"E 140.24\'', "kind": "bearing"}]})
        self.assertEqual([v for _, _, v in pc[7]["d"]], [140.24])
        self.assertEqual(len(pc[7]["b"]), 1)

    def test_truncated_neighbours_do_not_become_candidates(self):
        reads = {
            "e_3_w0": [{"raw": 'N 00°04\'51" W, 62', "kind": "bearing"},
                       {"raw": "N 00°04'", "kind": "bearing"}],
            "e_3_w1": [{"raw": '04\'51" W, 628.59\'', "kind": "bearing"},
                       {"raw": "28.59'", "kind": "distance"}],
        }
        pc = self._collect(reads)[3]
        self.assertEqual([v for _, _, v in pc["d"]], [628.59])
        self.assertEqual(len(pc["b"]), 1)
        self.assertAlmostEqual(pc["b"][0][2], 360 - (4 / 60 + 51 / 3600), places=4)

    def test_identical_distances_far_apart_are_both_kept(self):
        reads = {"e_1_w0": [{"raw": "50.00'", "kind": "distance"}],
                 "e_1_w4": [{"raw": "50.00'", "kind": "distance"}]}
        pc = self._collect(reads)[1]
        self.assertEqual(len(pc["d"]), 2)

    def test_kind_tag_does_not_decide(self):
        pc = self._collect({"e_2_w0": [{"raw": '124.97\'', "kind": "distance"},
                                       {"raw": 'S47°33\'35"W', "kind": "distance"}]})[2]
        self.assertEqual(len(pc["b"]), 1)
        self.assertEqual([v for _, _, v in pc["d"]], [124.97])


class EwHintTests(unittest.TestCase):
    def test_dropped_ew_takes_the_letter_from_a_complete_copy(self):
        per_seg = {1: {"b": [(0.0, 'N 89°54\'51" W', 270.0858)], "d": []},
                   2: {"b": [(0.0, 'N 89°54\'51"', 89.9142)], "d": []}}
        self.assertEqual(cogo_assemble.ew_hints(per_seg),
                         {("N", 89, 54, "51"): "W"})

    def test_conflicting_complete_copies_give_no_hint(self):
        per_seg = {1: {"b": [(0.0, 'N 89°54\'51" W', 0.0), (0.0, 'N 89°54\'51" E', 0.0)], "d": []}}
        self.assertEqual(cogo_assemble.ew_hints(per_seg), {})

    def test_build_courses_uses_the_hint(self):
        nodes = [(0.0, 0.0), (100.0, 0.0)]
        edges = [{"a": 0, "b": 1, "chain": 0, "t0": 0.0, "t1": 100.0}]
        per_edge = {0: [((0.0, 'N 89°54\'51"', 89.9142), None)]}
        no_hint = cogo_assemble.build_courses(per_edge, edges, nodes, 0.0, None, 0.5, 0.05)
        hinted = cogo_assemble.build_courses(per_edge, edges, nodes, 0.0, None, 0.5, 0.05,
                                             hints={("N", 89, 54, "51"): "W"})
        self.assertAlmostEqual(hinted[0]["azimuth"] % 180, 90.0858, places=3)
        self.assertIn(round(no_hint[0]["azimuth"], 3), (89.914, 270.086))


if __name__ == "__main__":
    unittest.main()
