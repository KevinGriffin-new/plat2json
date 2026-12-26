#!/usr/bin/env python3
"""Unit tests for eval/score/score_level.py and score_county.py."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import score_county  # noqa: E402
import score_level  # noqa: E402
import score_run  # noqa: E402

CLIFF = os.path.join(HERE, os.pardir, "reads", "glo_t28nr71w_cliff", "reads.json")


def _run(argv):
    """Output of score_level.main() for argv, run from a directory that holds
    none of the eval files."""
    out = io.StringIO()
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as elsewhere:
        os.chdir(elsewhere)
        try:
            with mock.patch.object(sys, "argv", ["score_level.py"] + argv), \
                    contextlib.redirect_stdout(out):
                score_level.main()
        finally:
            os.chdir(cwd)
    return out.getvalue()


def _county_key():
    with open(score_level.DEFAULT_KEY, encoding="utf-8") as fh:
        return json.load(fh)


class HarvestTests(unittest.TestCase):
    def test_text_blob_yields_quadrant_bearings_and_foot_marked_distances(self):
        blob = "R=1372.39' L=286.08' S42°46'04\"E CH=285.56' 1106.07' N.88°52'W. 45.00"
        self.assertEqual([(x["kind"], x["raw"]) for x in score_level.harvest(blob)], [
            ("bearing", 'S42°46\'04"E'),
            ("distance", "1372.39'"), ("distance", "286.08'"),
            ("distance", "285.56'"), ("distance", "1106.07'"),
        ])   # no seconds: not a bearing; no foot mark: not a distance

    def test_a_label_without_a_kind_is_read_as_a_bearing_before_a_distance(self):
        # a bearing that lost a quadrant letter is a bearing, not a distance of 58
        items = score_level.items_of(["N89°59'59\"W", "100.50'", 'S 26°40\'58"',
                                      "22.72", "3.4??"])
        self.assertEqual([x["kind"] for x in items],
                         ["bearing", "distance", "bearing", "distance", None])


class ValuesTests(unittest.TestCase):
    def test_each_value_counts_once_and_incomplete_labels_are_fragments(self):
        items = [{"raw": "N.88°52'W.", "kind": "bearing"},
                 {"raw": "N.88°52'W.", "kind": "bearing"},
                 {"raw": 'S 26°40\'58"', "kind": "bearing"},     # E/W letter dropped
                 {"raw": "140.22", "kind": "distance"},
                 {"raw": "140.22", "kind": "distance"},
                 {"raw": "3.4??", "kind": "distance"}]
        self.assertEqual(score_level.values(items), (
            [round(score_run.dms("N.88°52'W."), 4)], [140.22],
            ['S 26°40\'58"', "3.4??"]))

    def test_a_read_of_bare_labels(self):
        bearings, distances, fragments = score_level.values(
            score_level.items_of(["N.88°52'W.", 'S 26°40\'58"', "22.72"]))
        self.assertEqual((bearings, distances),
                         ([round(score_run.dms("N.88°52'W."), 4)], [22.72]))
        self.assertEqual(fragments, ['S 26°40\'58"'])

    def test_key_distances_come_from_distances_m_in_the_key_s_unit(self):
        metric = {"bearings_dms": ["N45°00'00\"E"], "distances_m": [30.25], "unit": "m"}
        self.assertEqual(score_level.key_values(metric), ([45.0], [30.25], score_level.TD_M))
        key = _county_key()
        self.assertEqual(score_level.key_values(key)[1:], (sorted(key["distances_m"]),
                                                           score_level.TD_FT))


class MatchTests(unittest.TestCase):
    def test_nearest_unused_value_within_tolerance(self):
        self.assertEqual(score_level.match([10.0, 10.01], [10.005], 0.02), 1)  # used once
        self.assertEqual(score_level.match([10.0], [10.0, 10.01], 0.02), 1)
        self.assertEqual(score_level.match([10.05], [10.0], 0.02), 0)         # too far
        self.assertEqual(score_level.match([10.0], [10.03], 0.02), 0)


class ScoreTests(unittest.TestCase):
    def test_a_read_against_the_committed_county_golden(self):
        target = score_level.key_values(_county_key())
        self.assertEqual((len(target[0]), len(target[1])), (48, 71))
        key = _county_key()
        distinct = []
        for b in key["bearings_dms"]:
            if b not in distinct:
                distinct.append(b)
        azimuths = [score_run.dms(b) for b in distinct]
        # a quadrant bearing at least a degree away from every golden bearing
        made_up = next(d for d in range(90) if all(abs(d - a) > 1 for a in azimuths))
        items = [{"raw": distinct[0], "kind": "bearing"},
                 {"raw": distinct[1], "kind": "bearing"},
                 {"raw": f'N{made_up}°00\'00"E', "kind": "bearing"},
                 {"raw": str(key["distances_m"][0]), "kind": "distance"},
                 {"raw": str(key["distances_m"][1]), "kind": "distance"},
                 {"raw": "99999.99", "kind": "distance"}]
        s = score_level.score(score_level.values(items), target, score_level.TD_FT)
        self.assertEqual(s["b"], {"read": 3, "target": 48, "found": 2, "kept": 2, "errors": 1})
        self.assertEqual(s["d"], {"read": 3, "target": 71, "found": 2, "kept": 2, "errors": 1})
        self.assertEqual(s["fragments"], 0)


class ScoreLevelMainTests(unittest.TestCase):
    def test_levels_are_scored_against_the_first_one(self):
        clean = [{"raw": "N.88°52'W.", "kind": "bearing"},
                 {"raw": "N.0°55'W.", "kind": "bearing"},
                 {"raw": "22.72", "kind": "distance"},
                 {"raw": "16.19", "kind": "distance"}]
        low = [clean[0],
               {"raw": "N.89°57'W.", "kind": "bearing"},     # a misread
               {"raw": "S.23°", "kind": "bearing"},          # incomplete
               clean[2], clean[3]]                           # one distance dropped
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ladder.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"L_clean": clean, "L_low": low}, fh)
            lines = _run([path]).strip().splitlines()
        self.assertIn("reference read 'L_clean' | 2 bearings, 2 distances", lines[0])
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[1].startswith("L_clean"))
        self.assertIn("errors 0 | fragments 0", lines[1])
        self.assertEqual(lines[2],
                         "L_low          | read   2b/  2d | BRG recall 1/2= 50% prec 1/2= 50%"
                         " | DIST recall 2/2=100% prec 2/2=100% | errors 1 | fragments 1")

    def test_committed_cliff_fixture_scores_in_place(self):
        lines = _run([CLIFF, "--ref", "L_27"]).strip().splitlines()
        with open(CLIFF, encoding="utf-8") as fh:
            levels = list(json.load(fh))
        self.assertEqual(sorted(l.split("|")[0].strip() for l in lines[1:]), sorted(levels))
        clean = next(l for l in lines[1:] if l.startswith("L_27"))
        self.assertIn("BRG recall 10/10=100%", clean)
        self.assertIn("DIST recall 18/18=100%", clean)
        self.assertIn("errors 0", clean)

    def test_a_text_blob_is_scored_against_the_county_golden(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "blob.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('scale 1" = 50\'   S89°58\'31"E 1106.07\'')
            lines = _run([path, "mylevel"]).strip().splitlines()
        self.assertIn("48 bearings, 71 distances", lines[0])
        self.assertTrue(lines[1].startswith("mylevel"))
        self.assertIn("BRG recall 1/48=  2% prec 1/1=100%", lines[1])
        self.assertIn("DIST recall 1/71=  1% prec 1/1=100%", lines[1])

    def test_one_read_against_another_named_by_file(self):
        with tempfile.TemporaryDirectory() as td:
            paths = {}
            for name, labels in (("a", ["N.88°52'W.", "22.72"]),
                                 ("b", ["N.88°52'W.", "N.0°55'W.", "22.72"])):
                paths[name] = os.path.join(td, f"{name}.json")
                with open(paths[name], "w", encoding="utf-8") as fh:
                    json.dump(labels, fh)
            lines = _run([paths["a"], "--ref", paths["b"]]).strip().splitlines()
        self.assertIn("reference read 'b.json' | 2 bearings, 1 distances", lines[0])
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith("a.json"))
        self.assertIn("BRG recall 1/2= 50% prec 1/1=100%", lines[1])
        self.assertIn("DIST recall 1/1=100%", lines[1])

    def test_bad_input_exits_with_a_message(self):
        cases = [
            (["missing.json"], "missing.json"),
            ([CLIFF, "--ref", "nope"], "--ref nope"),
            ([CLIFF, "--ref", "L_27", "--key", "k.json"], "not both"),
        ]
        for argv, message in cases:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as stopped:
                    _run(argv)
                self.assertIn(message, str(stopped.exception.code))


class ScoreCountyTests(unittest.TestCase):
    def test_the_embedded_read_scores_against_the_committed_golden(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score_county.main()
        self.assertIn("KEY (page0 vector text): 48 bearings, 71 distances", out.getvalue())
        self.assertIn("READ (blind raster VLM):  49 bearings, 71 distances", out.getvalue())
        self.assertIn("BEARINGS  recall 48/48 = 100%   precision 48/49 = 98%", out.getvalue())
        self.assertIn("DISTANCES recall 70/71 = 99%   precision 70/71 = 99%", out.getvalue())


if __name__ == "__main__":
    unittest.main()
