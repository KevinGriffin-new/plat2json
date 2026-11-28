#!/usr/bin/env python3
"""Unit tests for eval/harness/vlm_read.py (Wave 1: schema, salvage, autocontrast, retry)."""
import base64
import contextlib
import io
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vlm_read  # noqa: E402


class ExtractArrayTests(unittest.TestCase):
    def test_clean_and_empty(self):
        items, salvaged = vlm_read._extract_array_info(
            '[{"raw":"N 10°20\'30\\" E","kind":"bearing"},{"raw":"125.40","kind":"distance"}]'
        )
        self.assertFalse(salvaged)
        self.assertEqual(items, [
            {"raw": 'N 10°20\'30" E', "kind": "bearing"},
            {"raw": "125.40", "kind": "distance"},
        ])

        empty, salvaged_empty = vlm_read._extract_array_info("[]")
        self.assertEqual(empty, [])
        self.assertFalse(salvaged_empty)

    def test_repairs_unescaped_arcsecond_quotes(self):
        text = (
            '[{"raw":"N 84°04\'46" W","kind":"bearing"},'
            '{"raw":"S 12°30\'05"E","kind":"bearing"},'
            '{"raw":"N 00°05\'10"","kind":"bearing"},'
            '{"kind":"bearing","raw":"S 01°02\'03" W"},'
            '{"raw":"N 45°00\'00\\" E","kind":"bearing"}]'
        )
        items, salvaged = vlm_read._extract_array_info(text)
        self.assertTrue(salvaged)
        self.assertEqual([it["raw"] for it in items], [
            'N 84°04\'46" W',
            'S 12°30\'05"E',
            'N 00°05\'10"',
            'S 01°02\'03" W',
            'N 45°00\'00" E',
        ])

    def test_salvages_truncated_dense_tile(self):
        truncated = (
            '[{"raw":"N 84°04\'46" W","kind":"bearing"},'
            '{"raw":"215.60","kind":"distance"},'
            '{"raw":"S 15°22\'10\\" E","kind":"bearing"},'
            '{"raw":"S 01°12\''
        )
        items, salvaged = vlm_read._extract_array_info(truncated)
        self.assertTrue(salvaged)
        expected = [
            {"raw": 'N 84°04\'46" W', "kind": "bearing"},
            {"raw": "215.60", "kind": "distance"},
            {"raw": 'S 15°22\'10" E', "kind": "bearing"},
        ]
        self.assertEqual(items, expected)
        self.assertEqual(vlm_read.extract_array(truncated), expected)

    def test_fenced_and_prose(self):
        fenced = '```json\n[{"raw":"100.00","kind":"distance"}]\n```'
        items, salvaged = vlm_read._extract_array_info(fenced)
        self.assertFalse(salvaged)
        self.assertEqual(items, [{"raw": "100.00", "kind": "distance"}])

        prose = 'Here are the labels:\n[{"raw":"N 1°2\'3" W","kind":"bearing"}]\nDone.'
        items2, salvaged2 = vlm_read._extract_array_info(prose)
        self.assertTrue(salvaged2)
        self.assertEqual(items2, [{"raw": 'N 1°2\'3" W', "kind": "bearing"}])


class ReadTileTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tile = os.path.join(self._td.name, "tile_00.png")
        Image.new("RGB", (32, 32), (240, 240, 240)).save(self.tile)

    def tearDown(self):
        self._td.cleanup()

    def test_encode_tile_autocontrast(self):
        p = os.path.join(self._td.name, "faded.png")
        im = Image.new("L", (40, 20), 100)
        for x in range(20, 40):
            for y in range(20):
                im.putpixel((x, y), 140)
        im.save(p)

        raw_b64 = vlm_read.encode_tile(p, 896, autocontrast=False)
        ac_b64 = vlm_read.encode_tile(p, 896, autocontrast=True)
        im_raw = Image.open(io.BytesIO(base64.b64decode(raw_b64)))
        im_ac = Image.open(io.BytesIO(base64.b64decode(ac_b64)))
        self.assertEqual(im_raw.getextrema()[0], (100, 140))
        self.assertEqual(im_ac.getextrema()[0], (0, 255))

    def test_sends_schema_and_limits_with_7arg_positional_sig(self):
        seen = []

        def fake_post(url, payload, timeout):
            seen.append(payload)
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '[{"raw":"100.50","kind":"distance"}]'},
                }]
            }

        err = io.StringIO()
        with mock.patch.object(vlm_read, "_post_chat", side_effect=fake_post), \
                contextlib.redirect_stderr(err):
            path, items = vlm_read.read_tile(
                self.tile, "read {tile}", "http://127.0.0.1:8080",
                "qwen2.5-vl", 896, 0.0, 180,
            )

        self.assertEqual(path, self.tile)
        self.assertEqual(items, [{"raw": "100.50", "kind": "distance"}])
        self.assertEqual(len(seen), 1)
        req = seen[0]
        self.assertEqual(req["max_tokens"], 1536)
        self.assertEqual(req["repeat_penalty"], 1.08)
        self.assertEqual(req["presence_penalty"], 0.0)
        self.assertEqual(req["response_format"], vlm_read.RESPONSE_SCHEMA)
        self.assertEqual(err.getvalue(), "")

    def test_retries_without_response_format_on_400_and_500(self):
        for status_code in (400, 500):
            with self.subTest(status_code=status_code):
                calls = []

                def fake_post(url, payload, timeout, code=status_code):
                    calls.append(dict(payload))
                    if len(calls) == 1:
                        raise urllib.error.HTTPError(
                            url, code, "error", {}, io.BytesIO(b"json_schema unsupported")
                        )
                    return {
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {"content": '[{"raw":"N 12°34\'56" E","kind":"bearing"}]'},
                        }]
                    }

                err = io.StringIO()
                with mock.patch.object(vlm_read, "_post_chat", side_effect=fake_post), \
                        contextlib.redirect_stderr(err):
                    _, items = vlm_read.read_tile(
                        self.tile, "read {tile}", "http://127.0.0.1:8080",
                        "qwen2.5-vl", 896, 0.0, 180,
                    )

                self.assertEqual(len(calls), 2)
                self.assertIn("response_format", calls[0])
                self.assertNotIn("response_format", calls[1])
                self.assertEqual(items, [{"raw": 'N 12°34\'56" E', "kind": "bearing"}])
                self.assertIn(f"HTTP {status_code}", err.getvalue())
                self.assertIn("salvaged=True", err.getvalue())

    def test_warns_on_length_truncation(self):
        def fake_post(url, payload, timeout):
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "content": '[{"raw":"50.00","kind":"distance"},{"raw":"N 10°'
                    },
                }]
            }

        err = io.StringIO()
        with mock.patch.object(vlm_read, "_post_chat", side_effect=fake_post), \
                contextlib.redirect_stderr(err):
            _, items = vlm_read.read_tile(
                self.tile, "read {tile}", "http://127.0.0.1:8080",
                "qwen2.5-vl", 896, 0.0, 180,
            )

        self.assertEqual(items, [{"raw": "50.00", "kind": "distance"}])
        self.assertIn("finish='length'", err.getvalue())
        self.assertIn("salvaged=True", err.getvalue())


if __name__ == "__main__":
    unittest.main()
