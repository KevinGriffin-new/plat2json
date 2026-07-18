#!/usr/bin/env python3
"""Regression tests for fixed-scale printed-area scoring."""
import json
import subprocess
import sys


def test_fixed_area_scale_scores_physical_units(tmp_path):
    plan = {
        "lines": [
            [0, 0, 10, 0, "LOT"], [10, 0, 10, 10, "LOT"],
            [10, 10, 0, 10, "LOT"], [0, 10, 0, 0, "LOT"],
            [20, 0, 40, 0, "LOT"], [40, 0, 40, 10, "LOT"],
            [40, 10, 20, 10, "LOT"], [20, 10, 20, 0, "LOT"],
        ]
    }
    golden = {"parcels": [{"id": "A", "area": 100}, {"id": "B", "area": 200}]}
    plan_path = tmp_path / "plan.json"
    golden_path = tmp_path / "golden.json"
    plan_path.write_text(json.dumps(plan))
    golden_path.write_text(json.dumps(golden))

    result = subprocess.run(
        [sys.executable, "face_check.py", str(plan_path), "--no-stitch",
         "--min-area", "1", "--printed-sqft", str(golden_path),
         "--area-scale", "1"],
        capture_output=True, text=True, check=True,
    )
    assert "fixed scale: 1 printed-unit/unit^2 -> 2/2" in result.stdout


def test_area_scale_requires_golden(tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"lines": []}))
    result = subprocess.run(
        [sys.executable, "face_check.py", str(plan_path), "--area-scale", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "--area-scale requires --printed-sqft" in result.stderr
