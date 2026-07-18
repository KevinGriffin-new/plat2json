#!/usr/bin/env python3
"""Tests for strict central-parcel response parsing and blind aggregation."""
import unittest

from area_grid_read import aggregate_records, parse_response, parse_split


def response(crop_id, lot, area):
    return {
        "crop_id": crop_id,
        "parsed": {"status": "ok", "lot": lot, "area_m2": area},
    }


class ParserTests(unittest.TestCase):
    def test_accepts_strict_valid_pair(self):
        self.assertEqual(
            parse_response('{"status":"ok","lot":"12","area_m2":349}'),
            {"status": "ok", "lot": 12, "area_m2": 349.0},
        )
        self.assertEqual(
            parse_response('{"status":"ok","lot":"12","area_m2":"349 m²"}')["area_m2"],
            349.0,
        )

    def test_rejects_address_like_area_and_out_of_domain_lot(self):
        self.assertEqual(
            parse_response('{"status":"ok","lot":12,"area_m2":26}')["reason"],
            "area_out_of_band",
        )
        self.assertEqual(
            parse_response('{"status":"ok","lot":130,"area_m2":349}')["reason"],
            "lot_out_of_domain",
        )

    def test_none_and_ambiguous_are_honest_nonreads(self):
        for status in ("none", "ambiguous"):
            self.assertEqual(parse_response(
                f'{{"status":"{status}","lot":null,"area_m2":null}}'
            )["status"], status)

    def test_published_class_band_rejects_plausible_hallucination(self):
        parsed = parse_response('{"status":"ok","lot":15,"area_m2":2000}')
        self.assertEqual(parsed["reason"], "area_outside_published_class_bands")

    def test_split_read_combines_two_blind_single_field_answers(self):
        self.assertEqual(
            parse_split('{"lot": 15}', '{"area_m2": "259 m²"}'),
            {"status": "ok", "lot": 15, "area_m2": 259.0},
        )


class AggregatorTests(unittest.TestCase):
    def test_requires_repeated_agreement_and_preserves_conflicts(self):
        parcels = aggregate_records([
            response("a", 1, 349.0),
            response("b", 1, 349.1),
            response("c", 2, 321.0),
            response("d", 3, 324.0),
            response("e", 3, 324.0),
            response("f", 3, 350.0),
            response("g", 3, 350.0),
        ])
        self.assertEqual(parcels[0]["status"], "READ")
        self.assertAlmostEqual(parcels[0]["area"], 349.05)
        self.assertEqual(parcels[1]["status"], "CONFLICT")
        self.assertEqual(parcels[2]["status"], "CONFLICT")
        self.assertEqual(parcels[3]["status"], "NOT_READ")


if __name__ == "__main__":
    unittest.main()
