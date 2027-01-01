#!/usr/bin/env python3
"""check_read_parse.py - does read_parse (split bearing+distance, drop
fragments) change score_run's pooled recall on cached reads?

    python check_read_parse.py <slug> <golden key.json> [--reads <_vlm_reads.json>]

Scores the cached ``_vlm_reads.json`` exactly the way ``score_run.py`` does
(quadrant-tolerant bearing recall <=3', distance recall <=0.2), once on the raw
reads and once after every read is passed through
``read_parse.split_bearing_distance``.  Pooled reads have no window positions,
so only the split / fragment-rejection part is exercised (not window merging).
A dev-set no-regression check: the second number must not fall below the first.
Stdlib only.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import score_run as sr   # noqa: E402
import read_parse as rp  # noqa: E402


def pooled(reads):
    def is_b(x):
        return x.get("kind", "") == "bearing" or ("kind" not in x and sr.dms(x["raw"]) is not None)

    def is_d(x):
        if x.get("kind", "") == "distance":
            return True
        raw = str(x.get("raw", ""))
        if "kind" not in x and sr.num(raw) is not None:
            return True
        return (x.get("kind", "") == "bearing" and sr.dms(raw) is None
                and bool(sr._FOOT_DIST_RE.match(raw)))
    vb = sorted({round(sr.dms(x["raw"]), 5) for x in reads
                 if is_b(x) and sr.dms(x["raw"]) is not None})
    vbc = [sr.dms_cands(x["raw"]) for x in reads if is_b(x) and sr.dms(x["raw"]) is not None]
    vd = sorted({round(sr.num(x["raw"]), 3) for x in reads
                 if is_d(x) and sr.num(x["raw"]) is not None})
    return vb, vbc, vd


def split_reads(reads):
    out = []
    for x in reads:
        b, d = rp.split_bearing_distance(x.get("raw", ""), x.get("kind"))
        if b:
            out.append({"raw": b, "kind": "bearing"})
        if d:
            out.append({"raw": d, "kind": "distance"})
    return out


def recall(reads, key):
    vb, vbc, vd = pooled(reads)
    gtb = sorted({round(v, 5) for s in key.get("bearings_dms", [])
                  if (v := sr.dms(s)) is not None})
    gtd = sorted({round(float(d), 3) for d in
                  (key.get("distances_m") or key.get("gt_legs_m") or [])})
    rb = sr.greedy_cands(gtb, vbc, 0.05, mod=True) if gtb else None
    rd = sr.greedy(gtd, vd, 0.2) if gtd else None
    return rb, len(gtb), rd, len(gtd), len(vb), len(vd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug"); ap.add_argument("key"); ap.add_argument("--reads", default=None)
    a = ap.parse_args()
    reads_path = a.reads or os.path.join(HERE, "_sources", a.slug, "_vlm_reads.json")
    reads = json.load(open(reads_path, encoding="utf-8"))
    key = json.load(open(a.key, encoding="utf-8"))
    b0 = recall(reads, key)
    # stationing ("+65.00", "10+00.00") is not a course length: legacy pooled
    # recall credited it by numeric coincidence, so also show the baseline with
    # those reads removed (apples to apples with the splitter, which rejects them)
    b0n = recall([x for x in reads if not rp.is_station(x.get("raw", ""))], key)
    b1 = recall(split_reads(reads), key)
    print(f"[{a.slug}] bearing recall {b0[0]}/{b0[1]} -> {b1[0]}/{b1[1]} | "
          f"distance recall {b0[2]}/{b0[3]} (no-stations baseline {b0n[2]}) -> {b1[2]}/{b1[3]} | "
          f"candidates bearings {b0[4]}->{b1[4]} distances {b0[5]}->{b1[5]}")


if __name__ == "__main__":
    main()
