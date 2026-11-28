#!/usr/bin/env python3
"""Union / majority merge of repeated blind reads.

usage: union_reads.py union|maj2|maj3 read1.json read2.json ...
Prints the merged JSON array to stdout. A label counts once per sample file;
'union' keeps everything seen, 'majN' keeps labels seen in >=N samples.
Labels are canonicalized by parsed (kind, rounded_value) rather than exact raw
whitespace so formatting differences across samples still vote together.
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCORE_DIR = os.path.normpath(os.path.join(HERE, "..", "score"))
if SCORE_DIR not in sys.path:
    sys.path.insert(0, SCORE_DIR)

import score_run  # noqa: E402


def canonical_key(item):
    """Canonical vote key (kind, rounded_value) for a read label."""
    raw = str(item.get("raw", "")).strip()
    kind = str(item.get("kind", "")).strip().lower()
    if kind == "bearing" or (not kind and score_run.dms(raw) is not None):
        v = score_run.dms(raw)
        if v is not None:
            return ("bearing", round(v % 360.0, 4))
        return ("bearing_raw", re.sub(r"\s+", " ", raw.upper()))
    if kind == "distance" or (not kind and score_run.num(raw) is not None):
        v = score_run.num(raw)
        if v is not None:
            return ("distance", round(v, 3))
        return ("distance_raw", re.sub(r"\s+", " ", raw.upper()))
    return (kind, re.sub(r"\s+", " ", raw))


def merge_reads(mode, sample_lists):
    need = {"union": 1, "maj2": 2, "maj3": 3}[mode]
    cnt = collections.Counter()
    keep = {}
    for items in sample_lists:
        seen = set()
        for x in items:
            k = canonical_key(x)
            if k in seen:
                continue
            seen.add(k)
            cnt[k] += 1
            keep.setdefault(k, x)
    return [keep[k] for k, c in cnt.items() if c >= need]


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    mode, files = args[0], args[1:]
    samples = [json.load(open(f, encoding="utf-8")) for f in files]
    print(json.dumps(merge_reads(mode, samples), ensure_ascii=False))


if __name__ == "__main__":
    main()
