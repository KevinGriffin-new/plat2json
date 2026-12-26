#!/usr/bin/env python3
"""Unit tests for eval/harness/vlm_read.py (Wave 1: schema, salvage, autocontrast,
retry; resumable reads)."""
import argparse
import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vlm_read  # noqa: E402


def _reply(content):
    """A llama-server chat completion carrying `content`."""
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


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


class RetryTests(unittest.TestCase):
    """A dropped connection, a timeout or a busy server gets more attempts;
    a refused connection or a rejected request does not."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tile = os.path.join(self._td.name, "tile_00.png")
        Image.new("RGB", (32, 32), (240, 240, 240)).save(self.tile)

    def _read(self, outcomes):
        """Answer the server with `outcomes` in order (an exception to raise, or
        a reply to return), recording every call. Returns (calls, items or None,
        stderr text, the RuntimeError raised or None)."""
        calls = []
        answers = iter(outcomes)

        def fake_post(url, payload, timeout):
            calls.append(dict(payload))
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        failure = None
        err = io.StringIO()
        with mock.patch.object(vlm_read, "_post_chat", side_effect=fake_post), \
                contextlib.redirect_stderr(err):
            try:
                items = vlm_read.read_tile(
                    self.tile, "read {tile}", "http://127.0.0.1:8080",
                    "qwen2.5-vl", 896, 0.0, 180, retries=2, backoff=0,
                )[1]
            except RuntimeError as e:
                items, failure = None, e
        return calls, items, err.getvalue(), failure

    def test_dropped_connection_and_timeouts_are_retried(self):
        reply = _reply('[{"raw":"100.50","kind":"distance"}]')
        dropped = ConnectionResetError("reset by peer")
        for trouble in (dropped, TimeoutError("timed out"),
                        urllib.error.URLError(TimeoutError("timed out"))):
            with self.subTest(error=type(trouble).__name__):
                calls, items, err, failure = self._read([trouble, reply])
                self.assertIsNone(failure)
                self.assertEqual(items, [{"raw": "100.50", "kind": "distance"}])
                self.assertEqual(len(calls), 2)
                self.assertIn("retrying (1/2)", err)

    def test_busy_server_statuses_are_retried(self):
        reply = _reply('[{"raw":"100.50","kind":"distance"}]')
        for code in (429, 502, 503, 504):
            with self.subTest(code=code):
                busy = urllib.error.HTTPError(
                    "http://127.0.0.1:8080", code, "busy", {}, io.BytesIO(b"server busy"))
                calls, items, err, failure = self._read([busy, reply])
                self.assertIsNone(failure)
                self.assertEqual(items, [{"raw": "100.50", "kind": "distance"}])
                self.assertEqual(len(calls), 2)
                self.assertIn(f"HTTP {code}; retrying (1/2)", err)

    def test_gives_up_after_the_configured_retries(self):
        dropped = ConnectionResetError("reset by peer")
        calls, items, err, failure = self._read([dropped, dropped, dropped])
        self.assertIsNotNone(failure)
        self.assertIsNone(items)
        self.assertEqual(len(calls), 3)
        self.assertIn("retrying (2/2)", err)
        self.assertIn("ConnectionResetError", str(failure))

    def test_refused_connection_is_not_retried(self):
        refused = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        calls, items, err, failure = self._read([refused])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(items)
        self.assertIn("Connection refused", str(failure))
        self.assertNotIn("retrying", err)

    def test_rejected_request_is_not_retried(self):
        missing = urllib.error.HTTPError(
            "http://127.0.0.1:8080", 404, "not found", {}, io.BytesIO(b"no route"))
        calls, items, err, failure = self._read([missing])
        self.assertEqual(len(calls), 1)
        self.assertIn("HTTP 404", str(failure))


class ReadAllTests(unittest.TestCase):
    """Tile results are saved as they arrive and reused by the next run."""

    def test_saved_results_depend_on_the_server_address(self):
        def args(url):
            return argparse.Namespace(url=url, model="qwen2.5-vl", max_side=896, temp=0.0,
                                      max_tokens=1536, repeat_penalty=1.08,
                                      presence_penalty=0.0, autocontrast=False)

        same = "http://192.168.50.219:8080"
        one = vlm_read.read_settings(args(same), "read {tile}")
        self.assertEqual(one, vlm_read.read_settings(args(same + "/"), "read {tile}"))
        for other in (args("http://192.168.50.219:8091"),          # another model, same name
                      argparse.Namespace(**{**vars(args(same)), "model": "qwen2.5-vl-32b"})):
            self.assertNotEqual(one, vlm_read.read_settings(other, "read {tile}"))
        self.assertNotEqual(one, vlm_read.read_settings(args(same), "read the {tile}"))

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tiles = []
        for i in range(3):
            path = os.path.join(self._td.name, f"tile_r0c{i}.png")
            Image.new("RGB", (40 + i, 32), (200, 200, 200)).save(path)
            self.tiles.append(path)
        self.ckpt = os.path.join(self._td.name, "reads_by_tile.json")
        self.settings = {"model": "qwen2.5-vl", "max_side": 896}

    def _saved(self):
        with open(self.ckpt, encoding="utf-8") as fh:
            return json.load(fh)["tiles"]

    def _names(self, tile):
        return [{"raw": os.path.basename(tile), "kind": "distance"}]

    def test_failed_tile_is_read_again_and_finished_tiles_are_not(self):
        def flaky(tile):
            if tile == self.tiles[1]:
                raise RuntimeError("server hiccup")
            return self._names(tile)

        results, failed, attempted = vlm_read.read_all(
            self.tiles, flaky, self.ckpt, self.settings, workers=1, every=1)
        self.assertEqual((attempted, list(failed)), (3, ["tile_r0c1.png"]))
        self.assertEqual(sorted(results), ["tile_r0c0.png", "tile_r0c2.png"])
        self.assertEqual(sorted(self._saved()), sorted(results))

        sent = []

        def fine(tile):
            sent.append(tile)
            return [{"raw": "1.00", "kind": "distance"}]

        results, failed, attempted = vlm_read.read_all(
            self.tiles, fine, self.ckpt, self.settings, workers=1)
        self.assertEqual((attempted, sent, failed), (1, [self.tiles[1]], {}))
        union = vlm_read.union_in_order(results, self.tiles)
        self.assertEqual([x["raw"] for x in union],
                         ["tile_r0c0.png", "1.00", "tile_r0c2.png"])

    def test_interrupted_run_keeps_finished_tiles_and_drops_the_rest(self):
        started, release = threading.Event(), threading.Event()

        def worker(tile):
            if tile != self.tiles[0]:
                started.set()
                release.wait(5)        # in flight until the test lets it finish
            return self._names(tile)

        def progress(name, items, error, done, total):
            if done == 1:              # Ctrl+C while the next tile is being read
                started.wait(5)
                threading.Timer(0.2, release.set).start()
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            vlm_read.read_all(self.tiles, worker, self.ckpt, self.settings,
                              workers=1, progress=progress)
        # the first tile and the one in flight are kept; the queued one is not
        self.assertEqual(sorted(self._saved()), ["tile_r0c0.png", "tile_r0c1.png"])

        sent = []

        def remaining(tile):
            sent.append(tile)
            return self._names(tile)

        results, failed, attempted = vlm_read.read_all(
            self.tiles, remaining, self.ckpt, self.settings, workers=1)
        self.assertEqual((attempted, sent), (1, [self.tiles[2]]))
        self.assertEqual(len(vlm_read.union_in_order(results, self.tiles)), 3)

    def test_results_are_reused_only_for_the_same_tiles_and_settings(self):
        sent = []

        def worker(tile):
            sent.append(tile)
            return [{"raw": "2.00", "kind": "distance"}]

        vlm_read.read_all(self.tiles, worker, self.ckpt, self.settings, workers=1)
        self.assertEqual(len(sent), 3)

        # same tiles, same settings: nothing is sent
        _, _, attempted = vlm_read.read_all(self.tiles, worker, self.ckpt,
                                            self.settings, workers=1)
        self.assertEqual(attempted, 0)

        # other read settings: every tile is read again
        _, _, attempted = vlm_read.read_all(self.tiles, worker, self.ckpt,
                                            {**self.settings, "max_side": 512},
                                            workers=1)
        self.assertEqual(attempted, 3)

        # a re-staged tile: only that one is read again
        del sent[:]
        Image.new("RGB", (300, 300), (10, 10, 10)).save(self.tiles[2])
        _, _, attempted = vlm_read.read_all(
            self.tiles, worker, self.ckpt, {**self.settings, "max_side": 512},
            workers=1)
        self.assertEqual((attempted, sent), (1, [self.tiles[2]]))


class MainTests(unittest.TestCase):
    def _stage(self):
        """A staged sheet directory with two tiles, and a fake server that
        refuses the connection for the second tile while `state["fail"]` is set."""
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        base = os.path.join(td.name, "_sources", "sheet")
        os.makedirs(base)
        tiles = []
        for i in range(2):
            path = os.path.join(base, f"tile_r0c{i}.png")
            Image.new("RGB", (32, 32), (200, 200, 200)).save(path)
            tiles.append(path)
        with open(os.path.join(base, "_readplan.json"), "w", encoding="utf-8") as fh:
            json.dump({"tiles": tiles, "read_prompt_template": "read {tile}"}, fh)
        sent = []
        state = {"fail": True}

        def fake_post(url, payload, timeout):
            prompt = payload["messages"][0]["content"][0]["text"]
            sent.append(prompt)
            if "tile_r0c1" in prompt:
                if state["fail"]:
                    raise urllib.error.URLError(
                        ConnectionRefusedError(61, "Connection refused"))
                return _reply("[]")
            return _reply('[{"raw":"1.00","kind":"distance"}]')

        def run(*extra):
            with mock.patch.object(vlm_read, "HERE", td.name), \
                    mock.patch.object(sys, "argv", ["vlm_read.py", "sheet", *extra]), \
                    mock.patch.object(vlm_read, "_post_chat", side_effect=fake_post), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                return vlm_read.main()

        return base, sent, state, run

    def test_failed_run_keeps_the_reads_file_and_a_rerun_reads_only_the_failed_tile(self):
        base, sent, state, run = self._stage()
        reads_path = os.path.join(base, "_vlm_reads.json")
        earlier = [{"raw": "9.99", "kind": "distance"}]
        with open(reads_path, "w", encoding="utf-8") as fh:
            json.dump(earlier, fh)

        with self.assertRaises(SystemExit) as stopped:
            run()
        self.assertEqual(stopped.exception.code, 1)
        with open(reads_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), earlier)       # not replaced by a partial read
        with open(os.path.join(base, "_vlm_reads_by_tile.json"), encoding="utf-8") as fh:
            self.assertEqual(list(json.load(fh)["tiles"]), ["tile_r0c0.png"])
        self.assertEqual(len(sent), 2)

        state["fail"] = False
        run()
        self.assertEqual(len(sent), 3)                     # only the failed tile was sent again
        with open(reads_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), [{"raw": "1.00", "kind": "distance"}])

    def test_complete_run_exits_normally_and_writes_the_reads_file(self):
        base, sent, state, run = self._stage()
        state["fail"] = False
        self.assertIsNone(run())
        with open(os.path.join(base, "_vlm_reads.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), [{"raw": "1.00", "kind": "distance"}])

        run()                                                # nothing left to read
        self.assertEqual(len(sent), 2)

    def test_a_rerun_against_another_server_reads_every_tile_again(self):
        base, sent, state, run = self._stage()
        state["fail"] = False
        run()
        self.assertEqual(len(sent), 2)
        run("--url", "http://192.168.50.219:8091")      # another model under the same name
        self.assertEqual(len(sent), 4)                 # nothing read by the first server is reused


if __name__ == "__main__":
    unittest.main()
