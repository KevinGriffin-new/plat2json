#!/usr/bin/env python3
"""Synthetic periodic dash-train detector regressions."""
import unittest

import cv2
import numpy as np

from plat2json import (
    _period_two_score,
    _period_three_score,
    _periodic_member_pattern,
    dash_trains,
)


class PatternTests(unittest.TestCase):
    def test_alternating_long_short_pattern_passes(self):
        self.assertGreater(
            _periodic_member_pattern([30, 5, 29, 6, 31, 5, 30]),
            0.9,
        )

    def test_uniform_and_irregular_patterns_fail_periodic_gate(self):
        self.assertIsNone(_periodic_member_pattern([20, 21, 19, 20, 21, 20]))
        self.assertIsNone(_periodic_member_pattern([30, 31, 29, 5, 6, 5, 30]))

    def test_alternating_gaps_pass_lag_two_gate(self):
        self.assertGreater(_period_two_score([8, 24, 9, 23, 8, 25]), 0.8)
        self.assertLess(_period_two_score([8, 13, 27, 9, 20, 15]), 0.75)
        self.assertIsNone(_period_two_score([15, 16, 14, 15, 16, 15]))

    def test_chain_line_passes_lag_three_gate(self):
        # dash-DOUBLE-dot: long·short·short repeating (ISO chain/phantom)
        # measured off 0125 p16: dash ~17px, dot ~4px @ 200dpi
        self.assertGreater(
            _period_three_score([17, 4, 4, 17, 4, 4, 17, 4, 4, 17, 4, 4]),
            0.8,
        )
        # dash-dot (period 2) must NOT pass the period-3 gate
        self.assertIsNone(_period_three_score([17, 4, 17, 4, 17, 4, 17, 4]))
        # uniform dashes must NOT pass
        self.assertIsNone(_period_three_score([17, 17, 17, 17, 17, 17]))
        # irregular must NOT pass
        self.assertIsNone(_period_three_score([17, 4, 30, 5, 17, 4, 22, 5, 17]))

    def test_periodic_detector_accepts_round_dots_only_inside_dash_seeded_line(self):
        image = np.zeros((120, 760), np.uint8)
        x = 20
        for index in range(14):
            if index % 2 == 0:
                cv2.rectangle(image, (x, 57), (x + 30, 63), 255, -1)
                x += 55
            else:
                cv2.circle(image, (x, 60), 3, 255, -1)
                x += 45
        lines = dash_trains(
            image, line_px=50, polys=[], min_members=5,
            gap_px=80, lat_px=6, periodic=True,
        )
        self.assertEqual(len(lines), 1)
        self.assertGreater(lines[0][1][0] - lines[0][0][0], 500)

    def test_periodic_mode_preserves_uniform_trains(self):
        image = np.zeros((120, 760), np.uint8)
        for x in range(20, 700, 55):
            cv2.rectangle(image, (x, 57), (x + 25, 63), 255, -1)
        uniform = dash_trains(image, line_px=50, polys=[], periodic=False)
        periodic = dash_trains(image, line_px=50, polys=[], periodic=True)
        self.assertEqual(len(uniform), 1)
        self.assertEqual(len(periodic), 1)

    def test_periodic_mode_accepts_bounded_lot_divider(self):
        image = np.zeros((100, 300), np.uint8)
        x = 20
        for index in range(7):
            if index % 2 == 0:
                cv2.rectangle(image, (x, 47), (x + 25, 53), 255, -1)
                x += 45
            else:
                cv2.circle(image, (x, 50), 3, 255, -1)
                x += 35
        lines = dash_trains(image, line_px=50, polys=[], periodic=True)
        self.assertEqual(len(lines), 1)
        self.assertGreater(lines[0][1][0] - lines[0][0][0], 200)


if __name__ == "__main__":
    unittest.main()
