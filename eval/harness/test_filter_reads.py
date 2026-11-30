import filter_reads as F

def test_fragments_keeps_parseable_and_drops_empty_bearing():
    items = [
        {"raw": "N 12°34'56\" E", "kind": "bearing"},
        {"raw": "Length: 215.11'", "kind": "distance"},
        {"raw": "???", "kind": "bearing"},
    ]
    kept, st = F.filter_items(items, [], mode="fragments")
    assert [i["raw"] for i in kept] == ["N 12°34'56\" E", "Length: 215.11'"]
    assert st["format_dropped"] == 1

def test_format_drops_length_prefix_and_coordinates():
    items = [
        {"raw": "N 12°34'56\" E", "kind": "bearing"},
        {"raw": "Length: 215.11'", "kind": "distance"},
        {"raw": "123.45", "kind": "distance"},
        {"raw": "702,613.8799'", "kind": "distance"},
    ]
    kept, st = F.filter_items(items, [], mode="format")
    assert [i["raw"] for i in kept] == ["N 12°34'56\" E", "123.45"]
    assert st["format_dropped"] == 2

def test_no_geometry_bearing_geom_is_format_only():
    items = [{"raw": "123.45", "kind": "distance"}]
    kept, st = F.filter_items(items, [], mode="bearing-geom")
    assert kept == items
    assert st["geom_skipped_no_lines"] == 1
