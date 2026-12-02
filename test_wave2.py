#!/usr/bin/env python3
"""Unit tests for Wave 2 fixes (assoc_study, score_run, plat2json, union_reads)."""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import fitz
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("eval/harness", "eval/score", "eval/queue"):
    p = os.path.join(HERE, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import assoc_study  # noqa: E402
import score_run  # noqa: E402
import union_reads  # noqa: E402


class AssocStudyTests(unittest.TestCase):
    def test_crop_windows_vertical_line_rotates_upright_us_drafting(self):
        # Vertical line at x=150 from y=60 to y=180; place a dark marker on its
        # WEST (left, x=130) side and near the SOUTH (bottom, y=155) end.
        # Under US drafting convention (read from right, bottom-to-top -> rotated
        # -90 deg CW in y-down image): west moves to TOP, south moves to LEFT.
        img = np.full((260, 300), 255, dtype=np.uint8)
        cv2.line(img, (150, 60), (150, 180), 0, 2)
        cv2.circle(img, (130, 155), 5, 0, -1)

        wins = assoc_study._crop_windows(img, (150, 60, 150, 180), 40, 1100, 200)
        self.assertEqual(len(wins), 1)
        band = wins[0]
        h, w = band.shape
        # Check dark pixels outside the central horizontal line (y around h//2)
        upper_left = (band[:h // 2 - 5, :w // 2] < 128).sum()
        lower_right = (band[h // 2 + 5:, w // 2:] < 128).sum()
        self.assertGreater(upper_left, 20)
        self.assertEqual(lower_right, 0)

    def test_crop_windows_near_edge_stays_centered_with_white_padding(self):
        img = np.full((240, 240), 255, dtype=np.uint8)
        # Vertical line only 12 px from left edge, band_px=50 (much larger than 12)
        cv2.line(img, (12, 30), (12, 170), 0, 2)
        wins = assoc_study._crop_windows(img, (12, 30, 12, 170), 50, 1100, 200)
        self.assertEqual(len(wins), 1)
        band = wins[0]
        self.assertEqual(band.shape[0], 100)
        ys, _ = np.where(band < 128)
        self.assertGreater(len(ys), 50)
        self.assertAlmostEqual(float(ys.mean()), 50.0, delta=1.5)
        # Top padded region (off-page west of x=0) must be pure white (255)
        self.assertEqual(int(band[:10, :].min()), 255)

    def test_page_segments_unions_across_pm90_seam(self):
        doc = fitz.open()
        page = doc.new_page(width=400, height=400)
        shape = page.new_shape()
        # Dashed vertical line oscillating +89.8 deg and -89.8 deg across the seam
        x = 200.0
        for k in range(6):
            y0 = 40.0 + k * 25.0
            y1 = y0 + 20.0
            dx = 0.07 if k % 2 == 0 else -0.07  # +-0.2 deg around vertical
            shape.draw_line(fitz.Point(x, y0), fitz.Point(x + dx, y1))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()

        segs = assoc_study._page_segments(page, min_len=40.0, gap=8.0)
        self.assertEqual(len(segs), 1)
        x0, y0, x1, y1 = segs[0]
        self.assertGreater(math.hypot(x1 - x0, y1 - y0), 140.0)
        doc.close()


class ScoreRunTests(unittest.TestCase):
    def test_dms_strict_ns_ew_tokens(self):
        self.assertAlmostEqual(score_run.dms('N 89°15\'00" WEST'), 270.75, places=4)
        self.assertAlmostEqual(score_run.dms('S 12°30\'00" W (MEASURED)'), 192.5, places=4)
        self.assertAlmostEqual(score_run.dms("N.88°52'W."), 360 - (88 + 52 / 60), places=4)
        self.assertAlmostEqual(score_run.dms('NORTH 45°00\'00" EAST'), 45.0, places=4)
        self.assertAlmostEqual(score_run.dms('N 0°00\'00" E'), 0.0, places=4)
        # 'MEASURED' must NOT trigger E; dms_cands emits both S..E and S..W
        cands = score_run.dms_cands('S 26°40\'58" (MEASURED)')
        self.assertEqual(len(cands), 2)
        ang = 26 + 40 / 60 + 58 / 3600
        self.assertAlmostEqual(cands[0], 180 - ang, places=4)
        self.assertAlmostEqual(cands[1], 180 + ang, places=4)

    def test_greedy_cands_picks_closest_within_tol(self):
        # First read has two candidates [10.04, 10.00]; second has [10.02].
        # Without early break, truth 10.00 consumes read 0 (d=0.00) and truth
        # 10.02 consumes read 1 (d=0.00) -> 2 hits. With the old early break,
        # read 0 stopped at d=0.04 so read 1 (d=0.02) stole truth 10.00,
        # leaving truth 10.02 unmatched if tol=0.03!
        hit = score_run.greedy_cands([10.00, 10.02], [[10.04, 10.00], [10.02]], tol=0.05)
        self.assertEqual(hit, 2)
        # Tight case where old early break directly loses a match:
        # truth=[10.00, 10.06], pool=[[10.04, 10.00], [10.03]], tol=0.045:
        # old break picks read 1 (d=0.03 < 0.04) for 10.00, leaving read 0
        # (10.04, d=0.02 from 10.06)... make truth=[10.00, 10.025], tol=0.04:
        # read 0=[10.035, 10.00], read 1=[10.02] -> if read 1 steals 10.00,
        # read 0 is 0.01 away from 10.025. Make read 0=[10.035, 10.00], read 1=[10.03],
        # truth=[10.00, 10.07], tol=0.045:
        # 10.07 matches 10.03 (d=0.04) ONLY if read 1 wasn't stolen by 10.00!
        hit2 = score_run.greedy_cands([10.00, 10.07], [[10.035, 10.00], [10.03]], tol=0.045)
        self.assertEqual(hit2, 2)

    def test_due_north_golden_not_dropped_and_segaz_y_sign(self):
        # Y-up NE 30 deg line vs Y-down NE 30 deg line
        dx = 100 * math.sin(math.radians(30))
        dy = 100 * math.cos(math.radians(30))
        self.assertAlmostEqual(score_run.segaz([[0, 0, dx, dy]])[0], 30.0, places=4)
        self.assertAlmostEqual(
            score_run.segaz([[0, 200, dx, 200 - dy]], y_down=True)[0], 30.0, places=4
        )

        # End-to-end score_run.main() check that N 0°00'00" E golden is counted
        slug = "_test_wave2_due_north"
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "_sources", slug)
            os.makedirs(src_dir, exist_ok=True)
            with open(os.path.join(src_dir, "_plan_plat2json.json"), "w") as f:
                json.dump({"lines": [[0, 0, 0, 100], [0, 0, dx, dy]]}, f)
            with open(os.path.join(src_dir, "_vlm_reads.json"), "w") as f:
                json.dump([
                    {"raw": 'N 0°00\'00" E', "kind": "bearing"},
                    {"raw": 'N 30°00\'00" E', "kind": "bearing"},
                    {"raw": "100.00", "kind": "distance"},
                ], f)
            gt_path = os.path.join(td, "gt.json")
            with open(gt_path, "w") as f:
                json.dump({"bearings_dms": ['N 0°00\'00" E', 'N 30°00\'00" E'],
                           "distances_m": [100.0]}, f)
            buf = io.StringIO()
            old_argv, old_here = sys.argv, score_run.HERE
            sys.argv = ["score_run.py", slug, "--gt", gt_path]
            score_run.HERE = td
            try:
                with contextlib.redirect_stdout(buf):
                    score_run.main()
            finally:
                sys.argv = old_argv
                score_run.HERE = old_here
            out = buf.getvalue()
            self.assertIn("bearing recall: 2/2", out)
            self.assertIn("bearings 2/2 match a segment azimuth", out)

    def test_apostrophe_dms_and_mistagged_foot_distance_rescue(self):
        # Real NCDOT randolph VLM outputs where ° was read as '
        self.assertAlmostEqual(score_run.dms("N 04'24'25"), 4 + 24 / 60 + 25 / 3600, places=4)
        cands = score_run.dms_cands("N 01'41'08")
        self.assertEqual(len(cands), 2)
        self.assertAlmostEqual(cands[1], 360 - (1 + 41 / 60 + 8 / 3600), places=4)
        self.assertAlmostEqual(score_run.dms("104' 24'25"), 104 + 24 / 60 + 25 / 3600, places=4)
        self.assertAlmostEqual(score_run.dms("N 86'27'46\" E"), 86 + 27 / 60 + 46 / 3600, places=4)
        # Non-bearings must stay None
        for junk in ("140.22'", "+45.00", "18+33.15", "PNC DB 1765 PG 656", "88", "10' 20'"):
            self.assertIsNone(score_run.dms(junk), junk)

        # End-to-end score_run rescue of mistagged "140.22'" (kind=bearing)
        # while keeping station offsets "+45.00" / "18+33.15" rejected
        slug = "_test_wave2_rescue"
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "_sources", slug)
            os.makedirs(src_dir, exist_ok=True)
            with open(os.path.join(src_dir, "_plan_plat2json.json"), "w") as f:
                json.dump({"lines": [[0, 0, 100, 0]]}, f)
            with open(os.path.join(src_dir, "_vlm_reads.json"), "w") as f:
                json.dump([
                    {"raw": "N 86'27'46", "kind": "bearing"},
                    {"raw": "140.22'", "kind": "bearing"},
                    {"raw": "+45.00", "kind": "bearing"},
                    {"raw": "18+33.15", "kind": "bearing"},
                ], f)
            gt_path = os.path.join(td, "gt.json")
            with open(gt_path, "w") as f:
                json.dump({"bearings_dms": ['N86°27\'46"E'],
                           "distances_m": [140.22, 45.0]}, f)
            buf = io.StringIO()
            old_argv, old_here = sys.argv, score_run.HERE
            sys.argv = ["score_run.py", slug, "--gt", gt_path]
            score_run.HERE = td
            try:
                with contextlib.redirect_stdout(buf):
                    score_run.main()
            finally:
                sys.argv = old_argv
                score_run.HERE = old_here
            out = buf.getvalue()
            self.assertIn("bearing recall: 1/1", out)
            self.assertIn("distance recall: 1/2", out)  # 140.22 rescued, +45.00 rejected!


class Plat2JsonRasterTests(unittest.TestCase):
    def test_raster_png_direct_load_two_parcels_and_short_lot_line(self):
        with tempfile.TemporaryDirectory() as td:
            img_path = os.path.join(td, "plat.png")
            out_path = os.path.join(td, "out.json")
            # Two parcels separated by a road (two disconnected CCs) plus an
            # 80 px interior lot divider (would be dropped by old line_px*3=201)
            img = np.full((600, 900), 255, dtype=np.uint8)
            cv2.rectangle(img, (80, 100), (360, 420), 0, 3)
            # Short 85 px interior stub inside left parcel
            cv2.line(img, (80, 260), (165, 260), 0, 3)
            # Second parcel across the road
            cv2.rectangle(img, (520, 120), (800, 420), 0, 3)
            cv2.imwrite(img_path, img)

            subprocess.run(
                [sys.executable, os.path.join(HERE, "plat2json.py"),
                 img_path, out_path, "--dpi", "300", "--plot-scale", "250"],
                capture_output=True, text=True, check=True,
            )
            with open(out_path) as f:
                plan = json.load(f)
            lines = plan["lines"]
            self.assertGreater(len(lines), 6)
            xs = [c for L in lines for c in (L[0], L[2])]
            # Verify extent spans BOTH parcels (left ~80..360 px, right ~520..800 px)
            # At 300 dpi, 1:250: 720 px -> 720 / (300/72) * (25.4/72/1000*250) = 15.24 m
            self.assertGreater(max(xs) - min(xs), 13.0)
            self.assertLess(max(xs) - min(xs), 17.0)  # proves NO 4.17x upscale!


class UnionReadsTests(unittest.TestCase):
    def test_canonical_voting_ignores_whitespace_and_quote_variants(self):
        s1 = [
            {"raw": 'N 84°04\'46" W', "kind": "bearing"},
            {"raw": "125.40'", "kind": "distance"},
            {"raw": "999.99", "kind": "distance"},
        ]
        s2 = [
            {"raw": 'N84° 04\' 46"W', "kind": "bearing"},
            {"raw": "125.40", "kind": "distance"},
            {"raw": "888.88", "kind": "distance"},
        ]
        s3 = [
            {"raw": "N.84°04'46\" WEST", "kind": "bearing"},
            {"raw": "125.400", "kind": "distance"},
        ]
        m2 = union_reads.merge_reads("maj2", [s1, s2])
        self.assertEqual(len(m2), 2)
        m3 = union_reads.merge_reads("maj3", [s1, s2, s3])
        self.assertEqual(len(m3), 2)


if __name__ == "__main__":
    unittest.main()
