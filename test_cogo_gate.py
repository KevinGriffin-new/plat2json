#!/usr/bin/env python3
"""Focused regression tests for the dimension-read closure/area gate."""
import math
import unittest

import cogo_gate


def rectangle_ring(width=10.0, height=5.0, origin=(100.0, 200.0)):
    east, north = origin
    points = [
        [east, north],
        [east + width, north],
        [east + width, north + height],
        [east, north + height],
    ]
    return {"id": "rectangle", "area_m2": width * height, "ring": points}


def rectangle_reads(width=10.0, height=5.0):
    return [
        {"raw": f"{width:.3f}"},
        {"raw": f"{width:.3f}"},
        {"raw": f"{height:.3f}"},
        {"raw": f"{height:.3f}"},
        {"raw": "90°00'00\""},
        {"raw": "90°00'00\""},
        {"raw": "0°00'00\""},
        {"raw": "0°00'00\""},
    ]


class ObservationTests(unittest.TestCase):
    def test_duplicate_values_retain_occurrence_capacity(self):
        observations = cogo_gate.parse_observations(rectangle_reads())
        ten = next(item for item in observations
                   if item["kind"] == "distance" and item["value"] == 10.0)
        self.assertEqual(ten["occurrences"], 2)
        self.assertEqual(ten["source_indexes"], [0, 1])

    def test_359_heal_retains_raw_value_and_rule(self):
        observations = cogo_gate.parse_observations([
            {"raw": "359°"},
            {"raw": "35°55'00\""},
        ])
        bearing = next(item for item in observations if item["kind"] == "bearing")
        self.assertEqual(bearing["raw"], "35°55'00\"")
        self.assertEqual(bearing["normalized"], "359°55'00\"")
        self.assertEqual(bearing["heal_rule"], "leading-359-truncation-v1")


class TraverseTests(unittest.TestCase):
    def test_ring_courses_retain_common_frame_start(self):
        courses = cogo_gate.ring_courses(rectangle_ring()["ring"])
        self.assertEqual(courses[0]["start"], (100.0, 200.0))
        self.assertEqual(courses[0]["end"], (110.0, 200.0))

    def test_compass_adjustment_closes_and_is_length_proportional(self):
        courses = [
            {"azimuth": 90.0, "distance": 10.0},
            {"azimuth": 0.0, "distance": 5.0},
            {"azimuth": 270.0, "distance": 9.9},
            {"azimuth": 180.0, "distance": 5.0},
        ]
        raw = cogo_gate.traverse(courses, (100.0, 200.0))
        adjusted = cogo_gate.compass_adjust(raw)
        self.assertLess(adjusted["misclosure_m"], 1e-10)
        corrections = adjusted["corrections_EN"]
        ratio = math.hypot(*corrections[0]) / math.hypot(*corrections[1])
        self.assertAlmostEqual(ratio, 2.0)
        self.assertAlmostEqual(sum(item[0] for item in corrections),
                               -raw["residual_EN"][0])
        self.assertAlmostEqual(sum(item[1] for item in corrections),
                               -raw["residual_EN"][1])


class GateTests(unittest.TestCase):
    def test_exact_rectangle_passes_in_its_original_frame(self):
        artifact = cogo_gate.build_artifact(
            rectangle_reads(), [rectangle_ring()], [50.0], n_rings=1,
        )
        result = artifact["rings"][0]
        self.assertEqual(artifact["gate"]["status"], "PASS")
        self.assertEqual(result["gate"]["status"], "PASS")
        self.assertEqual(result["association"]["raw_traverse"]["origin"],
                         [100.0, 200.0])
        self.assertLess(result["adjustment"]["misclosure_m"], 1e-10)

    def test_failed_raw_gate_is_not_healed_by_adjustment(self):
        result = cogo_gate.process_ring(
            rectangle_ring(),
            cogo_gate.parse_observations(rectangle_reads()),
            printed_area=40.0,
            ring_id="bad-area",
        )
        self.assertEqual(result["gate"]["status"], "FLAGGED")
        self.assertNotIn("adjustment", result)

    def test_combination_cap_returns_not_read_without_greedy_fallback(self):
        result = cogo_gate.process_ring(
            rectangle_ring(),
            cogo_gate.parse_observations(rectangle_reads()),
            printed_area=50.0,
            ring_id="over-cap",
            max_combos=0,
        )
        self.assertEqual(result["gate"]["status"], "NOT_READ")
        self.assertEqual(result["association"]["reason"],
                         "combination_cap_exceeded")
        self.assertNotIn("adjustment", result)


if __name__ == "__main__":
    unittest.main()
