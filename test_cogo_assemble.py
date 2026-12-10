#!/usr/bin/env python3
"""Focused regression tests for COGO link-traverse validation."""
import unittest

import cogo_assemble


# Page coordinates are y-down, so north is negative y.
NODES = [(0.0, 0.0), (100.0, 0.0), (100.0, -100.0)]
EDGES = [
    {"a": 0, "b": 1, "chain": 0, "t0": 0.0, "t1": 100.0},
    {"a": 1, "b": 2, "chain": 1, "t0": 0.0, "t1": 100.0},
]
LINK = {
    "id": "corner",
    "start_EN": [0.0, 0.0],
    "end_EN": [100.0, 100.0],
    "segs": [{"edge": 0, "forward": True}, {"edge": 1, "forward": True}],
}


class LinkTraverseTests(unittest.TestCase):
    def test_exact_link_closes_to_known_control(self):
        courses = [
            {"seg": 0, "azimuth": 90.0, "distance": 100.0, "flags": []},
            {"seg": 1, "azimuth": 0.0, "distance": 100.0, "flags": []},
        ]
        report = cogo_assemble.validate_links([LINK], EDGES, NODES, courses, 0.0)[0]
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["precision"], "exact")
        self.assertEqual(report["residual_EN"], [0.0, 0.0])
        self.assertFalse(report["beyond_tolerance"])

    def test_wrong_course_is_reported_without_adjusting_it(self):
        courses = [
            {"seg": 0, "azimuth": 90.0, "distance": 100.0, "flags": []},
            {"seg": 1, "azimuth": 10.0, "distance": 100.0, "flags": []},
        ]
        report = cogo_assemble.validate_links([LINK], EDGES, NODES, courses, 0.0)[0]
        self.assertEqual(report["status"], "evaluated")
        self.assertGreater(report["misclosure"], 10.0)
        self.assertTrue(report["beyond_tolerance"])
        self.assertEqual(courses[1]["azimuth"], 10.0)

    def test_incomplete_course_is_not_evaluable(self):
        courses = [
            {"seg": 0, "azimuth": 90.0, "distance": 100.0, "flags": []},
            {"seg": 1, "azimuth": 0.0, "flags": ["partial_course"]},
        ]
        report = cogo_assemble.validate_links([LINK], EDGES, NODES, courses, 0.0)[0]
        self.assertEqual(report["status"], "not_evaluable")
        self.assertIn("edge_1_needs_one_complete_course", report["reason"])

    def test_malformed_link_is_reported_not_raised(self):
        report = cogo_assemble.validate_links(["not-a-link"], EDGES, NODES, [], 0.0)[0]
        self.assertEqual(report["status"], "not_evaluable")
        self.assertEqual(report["reason"], "each link must be an object")


class NeedsHumanTests(unittest.TestCase):
    """needs_human_reasons: closure alone is not enough."""

    def reasons(self, **kw):
        base = dict(n_courses=10, n_flagged=0, n_faces=2, faces_full=2,
                    bad_rings=0, bad_links=0, n_inliers=10, n_bearings=10)
        base.update(kw)
        return cogo_assemble.needs_human_reasons(**base)

    def test_clean_assembly_needs_no_human(self):
        self.assertEqual(self.reasons(), [])

    def test_unclosed_face_fires_even_with_no_flags(self):
        r = self.reasons(faces_full=1)
        self.assertEqual(r, ["faces_not_fully_coursed:1/2"])

    def test_no_faces_or_no_courses_fire(self):
        self.assertIn("no_faces_found", self.reasons(n_faces=0, faces_full=0))
        self.assertIn("no_courses_read", self.reasons(n_courses=0))

    def test_ring_and_link_misclosure_still_fire(self):
        r = self.reasons(bad_rings=1, bad_links=2)
        self.assertIn("rings_beyond_tolerance:1", r)
        self.assertIn("links_beyond_tolerance:2", r)

    def test_rotation_fit_still_fires(self):
        self.assertTrue(any(x.startswith("rotation_inliers_low")
                            for x in self.reasons(n_inliers=3, n_bearings=10)))

    def test_flagged_fraction_threshold_is_strict_greater_than(self):
        mx = cogo_assemble.FLAGGED_COURSE_FRACTION_MAX
        n = 100
        at = int(mx * n)
        self.assertEqual(self.reasons(n_courses=n, n_flagged=at), [])
        r = self.reasons(n_courses=n, n_flagged=at + 1)
        self.assertEqual(len(r), 1)
        self.assertTrue(r[0].startswith("flagged_courses:"))

    def test_flagged_fraction_threshold_is_overridable(self):
        r = self.reasons(n_courses=10, n_flagged=3, flagged_max=0.2)
        self.assertEqual(len(r), 1)

    def test_t524_shape_is_flagged(self):
        """The shape that used to pass: 53/54 flagged, 0/3 faces coursed,
        no ring measured so nothing 'beyond tolerance'."""
        r = self.reasons(n_courses=54, n_flagged=53, n_faces=3, faces_full=0,
                         n_inliers=7, n_bearings=7)
        self.assertTrue(r)
        self.assertIn("faces_not_fully_coursed:0/3", r)


if __name__ == "__main__":
    unittest.main()
