#!/usr/bin/env python3
"""Synthetic fixed-scale pose and successor-union regressions."""
import unittest

import fabric_pose


def gated_rectangle():
    return {
        "gate": {"status": "PASS"},
        "rings": [{
            "ring_id": "subject",
            "gate": {
                "status": "PASS",
                "printed_area_m2": 200.0,
                "area_error_m2": 0.0,
            },
            "association": {
                "raw_traverse": {"misclosure_m": 0.0, "area_m2": 200.0},
            },
            "adjustment": {
                "method": "compass-rule-length-proportional-v1",
                "vertices": [[0, 0], [20, 0], [20, 10], [0, 10], [0, 0]],
            },
        }],
    }


def split_fabric():
    return {
        "provider": "synthetic",
        "epsg": 26910,
        "parcels": [
            {
                "label": "PID-A",
                "area": 100,
                "ring": [[100, 200], [110, 200], [110, 210], [100, 210]],
                "attrs": {"PARCEL_FABRIC_POLY_ID": 1, "PLAN_NUMBER": "NEW1"},
            },
            {
                "label": "PID-B",
                "area": 100,
                "ring": [[110, 200], [120, 200], [120, 210], [110, 210]],
                "attrs": {"PARCEL_FABRIC_POLY_ID": 2, "PLAN_NUMBER": "NEW1"},
            },
        ],
    }


class PoseTests(unittest.TestCase):
    def test_fixed_scale_pose_matches_successor_union(self):
        result = fabric_pose.fit_pose(
            gated_rectangle(), split_fabric(),
            rot_prior=0, rot_tolerance=0, rotation_step=0.1,
            cell_m=0.5, peaks_per_rotation=1,
        )
        best = result["best"]
        self.assertEqual(best["rotation_deg"], 0)
        self.assertAlmostEqual(best["translation_EN"][0], 100, delta=0.5)
        self.assertAlmostEqual(best["translation_EN"][1], 200, delta=0.5)
        self.assertAlmostEqual(best["footprint"]["iou"], 1.0, places=6)
        self.assertEqual(
            {parcel["pid"] for parcel in best["rings"][0]["parcels"]},
            {"PID-A", "PID-B"},
        )

    def test_nonpassing_gate_is_refused(self):
        artifact = gated_rectangle()
        artifact["gate"]["status"] = "FLAGGED"
        with self.assertRaisesRegex(ValueError, "overall PASS"):
            fabric_pose.fit_pose(artifact, split_fabric())

    def test_plan_json_duplicates_exact_closed_polyline_edges(self):
        gated = gated_rectangle()
        pose = fabric_pose.fit_pose(
            gated, split_fabric(), rot_prior=0, rot_tolerance=0,
            rotation_step=0.1, cell_m=0.5, peaks_per_rotation=1,
        )
        # The synthetic case has only two held-out parcels; pose geometry is
        # valid but the production identity threshold intentionally withholds
        # PASS. Set status here to isolate the interchange representation.
        pose["status"] = "PASS"
        plan = fabric_pose.build_plan_json(gated, pose)
        self.assertEqual(plan["gate"]["status"], "PASS")
        self.assertEqual(plan["gate"]["schema"], "plat2json-gate-v1")
        points = plan["polylines"][0][:-1]
        self.assertEqual(points[0], points[-1])
        expected = [
            [start[0], start[1], end[0], end[1], "PROPERTY_LINE"]
            for start, end in zip(points, points[1:])
        ]
        self.assertEqual(plan["lines"], expected)


if __name__ == "__main__":
    unittest.main()
