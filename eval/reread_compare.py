#!/usr/bin/env python3
"""reread_compare.py — diff a routed re-read against the goldens it replaces.

Pairs each re-read golden with the pre-router copy and reports what the
sheet-discipline router actually changed: lots dropped, lots kept, and
whether the areas of the surviving lots moved. Lots that vanish are the
ones that only ever existed on a rejected sheet.

    python eval/reread_compare.py --old <backup dir> --new eval/goldens_routed

A lot whose area *changed* is more interesting than one that disappeared:
it means both sheets claimed the same lot number with different areas, so
the pre-router golden was a blend of a real read and a wrong-sheet read.
"""
import argparse
import json
from pathlib import Path


def parcels(p):
    d = json.loads(Path(p).read_text())
    return {x["id"]: x["area"] for x in d.get("parcels", [])}, d.get("_provenance", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--tol", type=float, default=0.5,
                    help="m2 difference below which areas count as equal")
    a = ap.parse_args()

    rows = []
    for np_ in sorted(Path(a.new).glob("plr_*.printed_areas.json")):
        op = Path(a.old) / np_.name
        if not op.exists():
            continue
        old, _ = parcels(op)
        new, prov = parcels(np_)
        gone = sorted(set(old) - set(new))
        added = sorted(set(new) - set(old))
        moved = [k for k in set(old) & set(new)
                 if abs(old[k] - new[k]) > a.tol]
        # the count probe is an independent read of "how many lots does
        # this sheet have"; the richest kept sheet bounds what a correct
        # list read should return, so a re-read well under it is deficient
        # from read variance, not from routing.
        counts = prov.get("page_lot_counts", {})
        probe = max([c for c in counts.values() if isinstance(c, int)] or [0])
        rows.append({
            "app": np_.name[4:-len(".printed_areas.json")],
            "old_n": len(old), "new_n": len(new),
            "gone": gone, "added": added, "moved": moved,
            "pages": counts, "probe": probe,
            "deficient": len(new) < probe and len(old) >= probe,
        })

    tot_old = sum(r["old_n"] for r in rows)
    tot_new = sum(r["new_n"] for r in rows)
    print(f"{len(rows)} goldens re-read: {tot_old} lots -> {tot_new} lots "
          f"({tot_old - tot_new:+d})\n")
    for r in sorted(rows, key=lambda r: r["old_n"] - r["new_n"], reverse=True):
        d = r["old_n"] - r["new_n"]
        tag = "unchanged" if not d and not r["moved"] and not r["added"] else ""
        if r["deficient"]:
            tag = f"DO NOT PROMOTE — probe says {r['probe']} lots on a kept sheet"
        print(f"  {r['app']}: {r['old_n']:4} -> {r['new_n']:4} "
              f"({-d:+d}) {tag}")
        if r["gone"]:
            print(f"      dropped: {', '.join(r['gone'][:10])}"
                  + (" ..." if len(r["gone"]) > 10 else ""))
        if r["added"]:
            print(f"      NEW lots (router cannot add — check): "
                  f"{', '.join(r['added'][:10])}")
        if r["moved"]:
            print(f"      area changed on {len(r['moved'])} kept lots: "
                  f"{', '.join(r['moved'][:6])}")

    unchanged = [r for r in rows if r["old_n"] == r["new_n"]
                 and not r["moved"] and not r["added"]]
    deficient = [r for r in rows if r["deficient"]]
    print(f"\n{len(unchanged)}/{len(rows)} identical — the dropped sheets "
          f"contributed nothing, so the pre-router golden was already clean")
    if deficient:
        print(f"{len(deficient)}/{len(rows)} deficient re-reads (read variance, "
              f"not routing) — keep the old golden: "
              f"{', '.join(r['app'] for r in deficient)}")


if __name__ == "__main__":
    main()
