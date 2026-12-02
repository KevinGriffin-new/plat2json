#!/usr/bin/env python3
"""Unit tests for Wave 3 fixes (cogo_assemble, fit_arcs, arc_refine, close_arc_traverse, vlm_ground)."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "eval", "harness")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arc_refine         # noqa: E402
import close_arc_traverse # noqa: E402
import cogo_assemble as CA  # noqa: E402
import fit_arcs           # noqa: E402
import plan2dxf           # noqa: E402
import vlm_ground         # noqa: E402
import vlm_read           # noqa: E402


class CogoAssembleWave3Tests(unittest.TestCase):
    def test_collect_courses_preserves_repeated_lot_widths_beyond_one_stride(self):
        # 5 windows along chain 0, crop_w=100, crop_ov=20 -> stride=80
        # w0 & w1 both see the SAME 50.00' (within 1 stride -> dedupe to 1)
        # w2 sees a second lot's 50.00' (pos=160, 2 strides from w0 -> keep!)
        # w4 sees a third lot's 50.00' (pos=320, 2 strides from w2 -> keep!)
        reads = {
            "seg_0000_w0": [{"raw": "50.00'", "kind": "distance"}],
            "seg_0000_w1": [{"raw": "50.00", "kind": "distance"}],
            "seg_0000_w2": [{"raw": "50.00'", "kind": "distance"}],
            "seg_0000_w4": [{"raw": "50.00'", "kind": "distance"}],
        }
        per_seg = CA.collect_courses({}, reads, crop_w=100.0, crop_ov=20.0)
        ds = per_seg[0]["d"]
        self.assertEqual(len(ds), 3)
        self.assertEqual([pos for pos, _, _ in ds], [0.0, 160.0, 320.0])

    def test_pair_bd_respects_max_gap(self):
        bd = {
            "b": [(0.0, 'N 90°00\'00" E', 90.0)],
            "d": [(400.0, "100.00", 100.0)],
        }
        # Without max_gap they pair; with max_gap=150 they stay separate partials
        self.assertEqual(len(CA.pair_bd(bd, max_gap=None)), 1)
        pairs = CA.pair_bd(bd, max_gap=150.0)
        self.assertEqual(len(pairs), 2)
        self.assertIsNone(pairs[0][1])
        self.assertIsNone(pairs[1][0])

    def test_build_courses_recovers_dropped_ew_via_dms_cands(self):
        # Edge runs S 26°40'58" E (az ≈ 153.3172 deg) in Y-down coords:
        # dx = +sin(az)*100, dy = -cos(az)*100
        az_true = 180.0 - (26 + 40 / 60 + 58 / 3600)
        dx = 100.0 * math.sin(math.radians(az_true))
        dy = -100.0 * math.cos(math.radians(az_true))
        nodes = [(0.0, 0.0), (dx, dy)]
        edges = [{"a": 0, "b": 1, "chain": 0, "t0": 0.0, "t1": 100.0}]
        # VLM dropped trailing 'E'
        per_edge = {0: [((0.0, 'S 26°40\'58"', 26.6828), (0.0, "100.00", 100.0))]}
        courses = CA.build_courses(per_edge, edges, nodes, theta=0.0, scale=1.0,
                                   b_tol=0.5, d_tol=0.05)
        self.assertEqual(len(courses), 1)
        self.assertAlmostEqual(courses[0]["azimuth"], az_true, places=3)
        self.assertEqual(courses[0]["flags"], [])

    def test_planarize_zero_length_guard_and_edge_dedup(self):
        segs = [
            (0.0, 0.0, 0.0, 0.0),      # zero-length degenerate segment
            (0.0, 0.0, 100.0, 0.0),
            (0.0, 0.0, 100.0, 0.0),    # exact duplicate segment
            (100.0, 0.0, 0.0, 0.0),    # reversed duplicate segment
            (50.0, -50.0, 50.0, 50.0), # crossing segment
        ]
        nodes, edges = CA.planarize(segs, tol=2.0)
        self.assertEqual(len(nodes), 5)
        self.assertEqual(len(edges), 4)
        # Ensure all edges connect distinct unordered node pairs
        pairs = {(min(e["a"], e["b"]), max(e["a"], e["b"])) for e in edges}
        self.assertEqual(len(pairs), len(edges))

    def test_close_faces_preserves_shared_course_sense_and_stores_per_ring_senses(self):
        # Two adjacent 100x100 squares sharing the vertical middle edge (x=100)
        # Y-down coordinates: top y=0, bottom y=100
        segs = [
            (0.0, 0.0, 200.0, 0.0),     # top
            (0.0, 100.0, 200.0, 100.0), # bottom
            (0.0, 0.0, 0.0, 100.0),     # west
            (100.0, 0.0, 100.0, 100.0), # shared interior boundary
            (200.0, 0.0, 200.0, 100.0), # east
        ]
        nodes, edges = CA.planarize(segs, tol=2.0)
        faces = CA.extract_faces(nodes, edges)
        self.assertEqual(len(faces), 2)

        # Build exact courses for every edge (azimuth along edge a->b)
        courses = []
        for ei, e in enumerate(edges):
            ax, ay = nodes[e["a"]]
            bx, by = nodes[e["b"]]
            az = math.degrees(math.atan2(bx - ax, -(by - ay))) % 360.0
            courses.append({
                "seg": ei, "px": [ax, ay, bx, by],
                "azimuth": round(az, 4), "sense": +1,
                "distance": 100.0, "flags": [],
            })

        # Find the shared edge (appears in both faces)
        shared = set(ei for ei, _ in faces[0]) & set(ei for ei, _ in faces[1])
        self.assertEqual(len(shared), 1)
        shared_ei = next(iter(shared))

        rings, n_full = CA.close_faces(faces, edges, nodes, courses)
        self.assertEqual(n_full, 2)
        self.assertEqual(len(rings), 2)
        for r in rings:
            self.assertAlmostEqual(r["misclosure"], 0.0, places=3)
            self.assertEqual(len(r["senses"]), len(r["segs"]))

        # Shared edge must be traversed in OPPOSITE senses by the two rings
        s0 = rings[0]["senses"][rings[0]["segs"].index(shared_ei)]
        s1 = rings[1]["senses"][rings[1]["segs"].index(shared_ei)]
        self.assertEqual(s0 * s1, -1)
        # And the shared course's own canonical sense must NOT have been mutated
        self.assertEqual(courses[shared_ei]["sense"], +1)

    def test_to_world_lines_and_cli_north_up_contract(self):
        # Single 100x100 pt square in Y-down (y=100..200) on a 300 pt tall page,
        # scale = 2.0 ft/pt -> world square 200x200 ft at y_world = 200..400 ft!
        nodes = [(50.0, 100.0), (150.0, 100.0), (150.0, 200.0), (50.0, 200.0)]
        edges = [
            {"a": 0, "b": 1, "chain": 0, "t0": 0.0, "t1": 100.0},
            {"a": 1, "b": 2, "chain": 1, "t0": 0.0, "t1": 100.0},
            {"a": 2, "b": 3, "chain": 2, "t0": 0.0, "t1": 100.0},
            {"a": 3, "b": 0, "chain": 3, "t0": 0.0, "t1": 100.0},
        ]
        wlines = CA.to_world_lines(nodes, edges, scale=2.0, page_height_pt=300.0)
        # Edge 0 (top, y_pt=100) -> y_world = (300 - 100) * 2 = 400.0 (NORTH of bottom!)
        # Edge 2 (bottom, y_pt=200) -> y_world = (300 - 200) * 2 = 200.0
        self.assertEqual(wlines[0], [100.0, 400.0, 300.0, 400.0, "PROPERTY_LINE"])
        self.assertEqual(wlines[2], [300.0, 200.0, 100.0, 200.0, "PROPERTY_LINE"])

        # End-to-end CLI -> plan2dxf roundtrip
        with tempfile.TemporaryDirectory() as td:
            key_p = os.path.join(td, "_assoc_key.json")
            reads_p = os.path.join(td, "_assoc_reads.json")
            out_p = os.path.join(td, "plan.json")
            with open(key_p, "w") as f:
                json.dump({
                    "pdf": "test.pdf", "page": 0, "dpi": 400,
                    "page_height_pt": 300.0,
                    "segments": [[50, 100, 150, 100], [150, 100, 150, 200],
                                 [150, 200, 50, 200], [50, 200, 50, 100]],
                    "planar": {"nodes": nodes, "edges": edges},
                }, f)
            with open(reads_p, "w") as f:
                json.dump({
                    "seg_0000_w0": [{"raw": 'N 90°00\'00" E', "kind": "bearing"},
                                    {"raw": "200.00", "kind": "distance"}],
                    "seg_0001_w0": [{"raw": 'S 0°00\'00" E', "kind": "bearing"},
                                    {"raw": "200.00", "kind": "distance"}],
                    "seg_0002_w0": [{"raw": 'S 90°00\'00" W', "kind": "bearing"},
                                    {"raw": "200.00", "kind": "distance"}],
                    "seg_0003_w0": [{"raw": 'N 0°00\'00" E', "kind": "bearing"},
                                    {"raw": "200.00", "kind": "distance"}],
                }, f)
            subprocess.run(
                [sys.executable, os.path.join(HERE, "cogo_assemble.py"),
                 "--key", key_p, "--reads", reads_p, "--out", out_p],
                check=True, capture_output=True, text=True,
            )
            with open(out_p) as f:
                plan = json.load(f)
            self.assertEqual(plan["coords"], "world-north-up")
            self.assertEqual(plan["lines"][0], [100.0, 400.0, 300.0, 400.0, "PROPERTY_LINE"])
            self.assertEqual(plan["courses"][0]["px"], [100.0, 400.0, 300.0, 400.0])
            self.assertEqual(plan["rings"][0]["misclosure"], 0.0)
            # Valid DXF output via plan2dxf
            doc = plan2dxf.plan_to_dxf(plan)
            self.assertEqual(len(list(doc.modelspace().query("LINE"))), 4)


class ArcFittingWave3Tests(unittest.TestCase):
    def test_taubin_fit_circle_accuracy_and_collinear_guard(self):
        # Short 25-degree arc of R=100 centered at (50, -30)
        th = np.radians(np.linspace(10.0, 35.0, 15))
        P = np.column_stack((50.0 + 100.0 * np.cos(th), -30.0 + 100.0 * np.sin(th)))
        cx, cy, r, resid = fit_arcs.fit_circle(P)
        self.assertAlmostEqual(cx, 50.0, places=5)
        self.assertAlmostEqual(cy, -30.0, places=5)
        self.assertAlmostEqual(r, 100.0, places=5)
        self.assertLess(resid, 1e-6)

        # Collinear points -> infinite radius (never false-fits an arc)
        line_pts = np.column_stack((np.linspace(0, 50, 10), np.linspace(0, 25, 10)))
        _, _, r_line, _ = fit_arcs.fit_circle(line_pts)
        self.assertTrue(math.isinf(r_line) or r_line > 1e6)

    def test_merge_cocircular_absorbs_earlier_short_fragment(self):
        # Put a 3-point arc fragment BEFORE the 6-point seed arc in `chains`.
        # The old single-pass code marked the 3-pt fragment `used=True` before
        # the seed could absorb it!
        r = 50.0
        th_short = np.radians(np.linspace(0.0, 15.0, 3))
        th_seed = np.radians(np.linspace(15.0, 60.0, 6))
        frag_short = np.column_stack((r * np.cos(th_short), r * np.sin(th_short)))
        frag_seed = np.column_stack((r * np.cos(th_seed), r * np.sin(th_seed)))
        merged = fit_arcs.merge_cocircular([frag_short, frag_seed], tol=0.5)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]), 9)

    def test_arc_refine_span_handles_180_and_0_seam_wraps(self):
        # 90-degree arc crossing +/-180 deg (+135 to -135 = 135..225)
        # Old `e - s > 300` failed because 135 - (-135) = 270 <= 300!
        th1 = np.radians(np.linspace(135.0, 225.0, 12))
        P1 = np.column_stack((20.0 * np.cos(th1), 20.0 * np.sin(th1)))
        s1, e1 = arc_refine.arc_span_deg(P1, 0.0, 0.0)
        self.assertAlmostEqual(s1, 135.0, places=3)
        self.assertAlmostEqual(e1, 225.0, places=3)
        self.assertAlmostEqual(e1 - s1, 90.0, places=3)

        # 90-degree arc crossing 0/360 deg (315 to 45 -> 315..405)
        th2 = np.radians(np.linspace(315.0, 405.0, 12))
        P2 = np.column_stack((20.0 * np.cos(th2), 20.0 * np.sin(th2)))
        s2, e2 = arc_refine.arc_span_deg(P2, 0.0, 0.0)
        self.assertAlmostEqual(s2, 315.0, places=3)
        self.assertAlmostEqual(e2, 405.0, places=3)
        self.assertAlmostEqual(e2 - s2, 90.0, places=3)


class CloseArcTraverseAndGroundingTests(unittest.TestCase):
    def test_close_best_supports_4tuple_radial_entry_curve(self):
        lot11 = [
            {"line": ("S", 89, 42, 28, "E", 229.56)},
            {"line": ("N", 0, 17, 33, "E", 43.81)},
            {"curve": (280.00, (33, 36, 16), 0, 90)},  # unknown turn + radial entry
            {"line": ("S", 56, 41, 17, "W", 328.56)},
            {"line": ("N", 0, 6, 51, "W", 380.63)},
        ]
        res, turns = close_arc_traverse.close_best(lot11)
        self.assertIn(turns[0], (+1, -1))
        self.assertIsNotNone(res["misclosure"])

    def test_vlm_ground_patch_snap_bind_and_fallback(self):
        self.assertEqual(vlm_ground.snap_patch_size(2200, 2200, 1120), (1120, 1120))
        self.assertEqual(vlm_ground.snap_patch_size(2200, 1650, 896), (896, 672))
        for w, h in ((1000, 700), (2200, 1800), (500, 500)):
            nw, nh = vlm_ground.snap_patch_size(w, h, 896)
            self.assertEqual(nw % 28, 0)
            self.assertEqual(nh % 28, 0)
            self.assertLessEqual(max(nw, nh), 896)

        with tempfile.TemporaryDirectory() as td:
            tp = os.path.join(td, "tile.png")
            Image.new("RGB", (2240, 2240), (255, 255, 255)).save(tp)
            fake_resp = {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps([
                            {"raw": 'N 90°00\'00" E', "kind": "bearing", "bbox": [100, 200, 300, 240]}
                        ])
                    },
                }]
            }
            with mock.patch.object(vlm_read, "_post_chat", return_value=fake_resp):
                items = vlm_ground.ground_tile(tp, "http://127.0.0.1:8080", max_side=1120)
            # 2240 / 1120 = 2.0 exact scale factor
            self.assertEqual(items[0]["bbox"], [200.0, 400.0, 600.0, 480.0])

        # Bind grounded label to horizontal edge 0 (not vertical edge 1)
        edges_pt = [(0.0, 0.0, 100.0, 0.0), (100.0, 0.0, 100.0, 100.0)]
        reads, unbound = vlm_ground.bind_grounded_to_edges(
            [{"raw": 'N 90°00\'00" E', "kind": "bearing", "cx": 50.0, "cy": 8.0},
             {"raw": "100.00", "kind": "distance", "cx": 50.0, "cy": -8.0}],
            edges_pt,
        )
        self.assertEqual(unbound, [])
        self.assertIn("seg_0000_w0", reads)
        self.assertEqual(len(reads["seg_0000_w0"]), 2)

        # Fallback selects missing/flagged edges on faces
        faces = [[(0, True), (1, True), (2, True)]]
        courses = [
            {"seg": 0, "azimuth": 90.0, "distance": 100.0, "flags": []},
            {"seg": 1, "azimuth": 180.0, "distance": 100.0, "flags": ["bearing_residual_2.0deg"]},
        ]
        fb = vlm_ground.fallback_edge_ids(faces, courses, rings=[])
        self.assertEqual(fb, [1, 2])


if __name__ == "__main__":
    unittest.main()
