#!/usr/bin/env python3
"""score_level.py - score blind label reads against a reference read or a golden.

    python score/score_level.py reads/glo_t28nr71w_cliff/reads.json
    python score/score_level.py <reads.json> --ref <level or reads file>
    python score/score_level.py <reads.json> --key goldens/<sheet>.key_p<N>.json
    python score/score_level.py <blob.txt> [label]

A read is a list of {"raw": ..., "kind": "bearing"|"distance"} items (what
harness/vlm_read.py writes) or of bare labels. A file that holds several reads
({"L_27": [...], "L_14": [...]}: a degradation ladder) is scored one level at a
time. A plain-text file is harvested with the two patterns below, so the raw
output of any reader can be scored as it stands.

A bare label must hold one value. A line that carries several
("S.56°9'W. 1500. ft.", the shape of reads/blm_ms52a.reads.json) is not split.

What the levels are scored against, in order:
  --ref  a reference read: a level of the same file, or another reads file
  --key  a golden key; distances are read from "distances_m" whatever the key
         name says, in the unit the key's "unit" field gives
  none   a file of levels: its first level (the clean read)
         a single read:   goldens/county_test.key_p0.json

That golden and the fixtures under reads/ are in the repository, so no
_sources/ working copy is needed and the command runs from any directory.

Counted: a quadrant bearing (N/S ... E/W) as its azimuth, and a distance as
printed. Each distinct value counts once. A read value within tolerance of a
target value is a match, and each value matches at most once.
  recall     target values the read holds
  precision  read values the target holds
  errors     read values the target does not hold (precision misses)
  fragments  items that are neither (a bearing without both quadrant letters,
             a distance with a '?' in it)

Tolerances: bearings 0.02 deg (1.2 arcmin); distances 0.10 ft, or 0.03 m for a
key in metres. A read's distances are taken as printed, in feet.

Stdlib only. Label parsing is score_run.py's, the same the other scorers use.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import score_run  # noqa: E402

DEFAULT_KEY = os.path.join(HERE, os.pardir, "goldens", "county_test.key_p0.json")
TB_DEG = 0.02                 # bearings
TD_FT, TD_M = 0.10, 0.03      # distances, by the key's unit
TD_UNITS = {TD_FT: "ft", TD_M: "m"}

# plain-text harvest: a quadrant bearing to the second, and a foot-marked
# decimal distance
BRG = re.compile(r'[NS]\s*\d{1,2}°\s*\d{1,2}\'\s*\d{1,2}"\s*[EW]')
DIST = re.compile(r"(?<![\d.])\d{1,4}\.\d{2}'")


def harvest(text):
    """Items of a plain-text blob: every quadrant bearing and every foot-marked
    decimal distance in it."""
    items = [{"raw": m.group(0), "kind": "bearing"} for m in BRG.finditer(text)]
    items += [{"raw": m.group(0), "kind": "distance"} for m in DIST.finditer(text)]
    return items


def _classify(raw):
    """The kind of a label that came without one. score_run's parsers read it,
    bearings first, so the digits of a bearing are never taken for a distance
    (a bearing that lost a quadrant letter is still a bearing, and a fragment)."""
    if score_run._parse_dms(raw) is not None:
        return "bearing"
    return "distance" if score_run.num(raw) is not None else None


def items_of(read):
    """Items of one read as JSON: objects with "raw" (and "kind"), or strings."""
    items = []
    for x in read:
        if isinstance(x, str):
            items.append({"raw": x, "kind": _classify(x)})
        elif isinstance(x, dict) and x.get("raw") is not None:
            items.append({"raw": str(x["raw"]), "kind": x.get("kind") or _classify(str(x["raw"]))})
    return items


def load_reads(path):
    """{level name: items} from a reads file. A file that holds one read gives
    {None: items}; a plain-text file is harvested."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    try:
        data = json.loads(text)
    except ValueError:
        return {None: harvest(text)}
    if isinstance(data, dict):
        levels = {}
        for name, read in data.items():
            if isinstance(read, list):
                levels[str(name)] = items_of(read)
        if not levels:
            raise ValueError("no level holds a list of labels")
        return levels
    if isinstance(data, list):
        return {None: items_of(data)}
    raise ValueError("not a list of labels, a dict of levels, or plain text")


def values(items):
    """(bearings, distances, fragments): sorted distinct azimuths, sorted
    distinct distances, and the items that are neither."""
    bearings, distances, fragments = set(), set(), []
    for x in items:
        raw, kind = x["raw"], x.get("kind")
        if kind == "bearing":
            # score_run's parser: (angle, N/S letter or None, E/W letter or None)
            parsed = score_run._parse_dms(raw)
            if parsed is not None and parsed[1] and parsed[2]:
                bearings.add(round(score_run.dms(raw), 4))
            else:
                fragments.append(raw)
        elif kind == "distance":
            length = score_run.num(raw)
            if length is None:
                fragments.append(raw)
            else:
                distances.add(round(length, 2))
        else:
            fragments.append(raw)
    return sorted(bearings), sorted(distances), fragments


def key_values(key):
    """(bearings, distances, distance tolerance) of a golden key."""
    bearings = sorted({round(score_run.dms(s), 4) for s in key.get("bearings_dms", [])
                       if score_run.dms(s) is not None})
    if not bearings:
        bearings = sorted({round(float(a), 4) for a in key.get("bearings_az", [])})
    distances = sorted({round(float(d), 2) for d in
                        key.get("distances_m") or key.get("gt_legs_m") or []})
    return bearings, distances, TD_FT if key.get("unit") == "ft" else TD_M


def match(A, B, tol):
    """How many of A have a value in B within tol. Each value of B is used once,
    by its nearest value of A."""
    pool, hits = list(B), 0
    for a in A:
        best, gap = None, tol
        for i, b in enumerate(pool):
            if abs(b - a) < gap:
                best, gap = i, abs(b - a)
        if best is not None:
            hits += 1
            pool.pop(best)
    return hits


def score(read, target, tol_d):
    """Compare the values of one read with a target's (both as values() gives
    them). Returns per kind the read and target counts, how many target values
    the read holds (found), how many read values the target holds (kept), the
    rest of the read values (errors), and the read's fragment count."""
    out = {"fragments": len(read[2])}
    for name, (rv, tv, tol) in (("b", (read[0], target[0], TB_DEG)),
                                ("d", (read[1], target[1], tol_d))):
        found = match(tv, rv, tol)
        kept = match(rv, tv, tol)
        out[name] = {"read": len(rv), "target": len(tv), "found": found,
                     "kept": kept, "errors": len(rv) - kept}
    return out


def _share(n, m):
    return f"{100 * n / m:3.0f}%" if m else "  --"


def format_level(label, s):
    b, d = s["b"], s["d"]
    return (f"{label:14} | read {b['read']:3}b/{d['read']:3}d"
            f" | BRG recall {b['found']}/{b['target']}={_share(b['found'], b['target'])}"
            f" prec {b['kept']}/{b['read']}={_share(b['kept'], b['read'])}"
            f" | DIST recall {d['found']}/{d['target']}={_share(d['found'], d['target'])}"
            f" prec {d['kept']}/{d['read']}={_share(d['kept'], d['read'])}"
            f" | errors {b['errors'] + d['errors']} | fragments {s['fragments']}")


def _reference(ref, levels):
    """(items, name) of the reference read named by --ref: a level of the same
    file, or the one read in another file."""
    if ref in levels:
        return levels[ref], ref
    try:
        other = load_reads(ref)
    except (OSError, ValueError) as e:
        sys.exit(f"--ref {ref}: not a level of the reads file, and not a reads file ({e})")
    if len(other) != 1:
        sys.exit(f"--ref {ref}: holds {len(other)} levels; the reference must be one read")
    name = next(iter(other))
    return other[name], name or os.path.basename(ref)


def main():
    ap = argparse.ArgumentParser(
        description="Score blind label reads against a reference read or a golden key.")
    ap.add_argument("reads", help="reads file: a JSON list of {raw, kind} labels, a JSON "
                                  "object of named levels, or a plain-text blob")
    ap.add_argument("label", nargs="?", help="name to print for a file that holds one read")
    ap.add_argument("--ref", metavar="LEVEL|FILE",
                    help="score against a reference read: a level of the same file, or another reads file")
    ap.add_argument("--key", metavar="FILE",
                    help="score against this golden key (default: goldens/county_test.key_p0.json)")
    a = ap.parse_args()
    if a.ref and a.key:
        sys.exit("give --ref or --key, not both")
    try:
        levels = load_reads(a.reads)
    except (OSError, ValueError) as e:
        sys.exit(f"{a.reads}: {e}")

    tol_d = TD_FT
    if a.ref:
        ref_items, ref_name = _reference(a.ref, levels)
        target = values(ref_items)
        where = f"reference read '{ref_name}'"
    elif a.key or len(levels) == 1:
        path = os.path.normpath(a.key or DEFAULT_KEY)
        try:
            with open(path, encoding="utf-8") as fh:
                target = key_values(json.load(fh))
        except (OSError, ValueError) as e:
            sys.exit(f"{path}: {e}")
        tol_d = target[2]
        where = f"golden {os.path.relpath(path, HERE)}"
    else:
        ref_name = next(iter(levels))
        target = values(levels[ref_name])
        where = f"reference read '{ref_name}'"

    print(f"target: {where} | {len(target[0])} bearings, {len(target[1])} distances"
          f" | a match is within {TB_DEG:g} deg for a bearing"
          f" and {tol_d:g} {TD_UNITS[tol_d]} for a distance | each value counted once")
    for name, items in levels.items():
        label = name or a.label or os.path.basename(a.reads)
        print(format_level(label, score(values(items), target, tol_d)))


if __name__ == "__main__":
    main()
