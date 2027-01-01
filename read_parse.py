#!/usr/bin/env python3
"""read_parse.py - clean up raw VLM label reads before COGO assembly.

A strip crop is read by the VLM in overlapping windows.  Three things go wrong
that the assembler used to accept silently:

  1. the VLM returns the distance INSIDE the bearing string
     (``N37° 35' 20"E 140.24'``, ``S 89°41'50" E, 637``) so the distance never
     reached the course;
  2. a window boundary cuts a label, leaving fragments (``637`` for ``637.09'``,
     ``62`` for ``628.59'``, ``04'51" W`` for ``N 00°04'51" W``, ``N52° 2``)
     that became extra, wrong candidates on the same edge;
  3. dash-style DMS (``N 37-35-20 E``) and illegible-glyph DMS
     (``N00?04?46?W``) are not understood by ``score_run.dms``.

This module is deliberately small, stdlib-only and independent of any sheet:
``split_bearing_distance`` turns one raw read into (bearing, distance);
``drop_fragments`` removes candidates that are a truncated copy of a more
complete read in the same / an adjacent window.  ``score_run`` is NOT changed.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "eval", "score"))
import score_run  # noqa: E402

_MIN = r"['’′]"
_SEC_END = r"(?:[\"”″]|''|['’′])"

# D-MM-SS or D-MM with dash / en-dash / em-dash / "?" (illegible glyph) marks.
_DASH_QB = re.compile(
    r"(?P<ns>[NS])\s*\.?\s*(?P<d>\d{1,3})\s*[-–—?]\s*(?P<m>\d{1,2})"
    r"(?:\s*[-–—?'’′]\s*(?P<s>\d{1,2}(?:\.\d+)?))?"
    r"\s*(?:[\"”″?]|''|['’′])?\s*(?P<ew>[EW])?(?![A-Za-z])",
    re.I)
_DEG_GLYPH = re.compile(r"[°º˚⁰]")

# quadrant (or azimuth) bearing with a degree glyph.  Optional label prefix
# ("BRG=", "CHD BRG=", "Chd="), optional minutes / seconds.  _bearing_ok()
# decides whether what matched is complete enough to trust.
_PREFIX = (r"(?:[A-Za-z][A-Za-z .]*[=:]\s*|\([A-Za-z]{1,4}\)\s*|[EW]\s+(?=[NS]\s*\d))?")
_HEAD = re.compile(
    r"^\s*" + _PREFIX + r"(?P<b>(?P<ns>[NS])?\s*\.?\s*(?P<d>\d{1,3})\s*[°º˚⁰]\s*"
    r"(?:(?P<m>\d{1,2})\s*" + _MIN + r"\s*"
    r"(?:(?P<s>\d{1,2}(?:\.\d+)?)\s*" + _SEC_END + r"?)?)?"
    r"\s*(?P<ew>[EW](?![A-Za-z]))?)(?P<rest>.*)$", re.I | re.S)
# apostrophe-as-degree DMS the legacy parser understands ("N 04'24'25", "N11'57'38'")
_HEAD_APOS = re.compile(
    r"^\s*" + _PREFIX + r"(?P<b>(?P<ns>[NS])\s*\.?\s*(?P<d>\d{1,3})\s*['’′^d]\s*(?P<m>\d{1,2})\s*" + _MIN +
    r"\s*(?:(?P<s>\d{1,2}(?:\.\d+)?)\s*" + _SEC_END + r"?)?"
    r"\s*(?P<ew>[EW](?![A-Za-z]))?)(?P<rest>.*)$", re.I | re.S)
# a bare number, optionally with feet mark; "±" (approximate) is NOT accepted
_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_FEET = r"(?:['′’]|ft\.?|feet)?\.?"
_APPROX = r"[±]?"
_NUM_ONLY = re.compile(r"^\s*" + _APPROX + r"\s*(?P<num>" + _NUM + r")\s*" + _FEET + r"\s*" + _APPROX + r"\s*$", re.I)
_REST_NUM = re.compile(r"^[\s,;:/\-]*" + _APPROX + r"\s*(?P<num>" + _NUM + r")\s*" + _FEET + r"\s*" + _APPROX + r"\s*$", re.I)
# cut bearing fragment that ends in E/W followed by a distance: '0° E, 637.09''
_FRAG_DIST = re.compile(
    r"^.*?[EW]\s*[,;]?\s*(?P<num>" + _NUM + r")\s*" + _FEET + r"\s*$", re.I | re.S)


def _LABELLED_DIST_OK(s):
    """A distance-tagged read with letters in it, no degree/DMS marks and a
    usable number: the legacy ``score_run.num`` reading of 'Length: 215.11\''."""
    if not re.search(r"[A-Za-z]", s) or _DEG_GLYPH.search(s) or re.search(r"[\"”″]|\d['’′]\s*\d", s):
        return False
    return score_run.num(s) is not None


def normalize_marks(raw):
    """Rewrite dash / '?'-style quadrant DMS to the ° ' " form score_run parses.
    Strings that already carry a degree glyph are left alone."""
    s = str(raw).strip()
    if _DEG_GLYPH.search(s):
        return s

    def fix(m):
        out = f"{m.group('ns').upper()}{int(m.group('d'))}°{int(m.group('m'))}'"
        if m.group("s") is not None:
            out += f"{m.group('s')}\""
        if m.group("ew"):
            out += m.group("ew").upper()
        return out + " "
    return _DASH_QB.sub(fix, s, count=1).strip()


def _clean_distance(num_text):
    """Distance text -> itself, or None for an all-zero read ('00.00').  A
    leading-zero tail of a cut label ('07.50' from '407.50') is NOT rejected
    here: ``drop_fragments`` removes it when the complete read is present, and
    keeps it (as legacy did) when it is the only read."""
    t = num_text.strip()
    m = re.search(r"\d+(?:\.\d+)?", t.replace(",", ""))
    if not m or float(m.group()) == 0.0:
        return None
    return t


def is_station(raw):
    """'+65.00', '10+00.00', '-21.84': stationing / offsets, not course lengths."""
    return bool(re.match(r"^\s*[+\-−–]\s*\d", str(raw)) or re.search(r"\d\s*\+\s*\d", str(raw)))


def _bearing_ok(m):
    """Head-regex match -> complete enough to use as a bearing?

    * both quadrant letters, or minutes present: accepted.  A dropped N/S or
      E/W is resolved later (``score_run.dms_cands`` + the edge direction);
    * degrees-only ("28° W", "90°"): accepted ONLY when nothing follows; any
      trailing text means a cut label ("0° E, 637.09'", "N52° 2", "17°E
      124.97'"), which is a fragment, not a bearing."""
    if m.group("m") is not None or (m.group("ns") and m.group("ew")):
        return True
    return not m.group("rest").strip()


def split_bearing_distance(raw, kind=None):
    """One raw VLM read -> (bearing_raw | None, distance_raw | None).

    >>> split_bearing_distance('N37° 35\\' 20"E 140.24\\'')
    ('N37° 35\\' 20"E', "140.24'")
    The bearing is returned alone (no embedded distance), in a form
    ``score_run.dms`` parses.  Fragments are returned as None.

    ``kind`` is the VLM's own tag.  A bare number the VLM tagged "bearing" is
    NOT rescued as a distance: with no bearing text next to it there is no
    evidence it is a whole distance rather than a cut-off label ("47.18'" cut
    from "147.18'")."""
    s = normalize_marks(raw)
    if not s or is_station(s):
        return None, None
    for pat in (_HEAD, _HEAD_APOS):
        m = pat.match(s)
        if m and _bearing_ok(m):
            rest = m.group("rest").strip()
            dist = None
            if rest:
                r = _REST_NUM.match(rest)
                if r:
                    dist = _clean_distance(r.group("num") + ("'" if "'" in rest or "′" in rest or "’" in rest else ""))
            return m.group("b").strip(), dist
    m = _NUM_ONLY.match(s)
    if m:
        if kind == "bearing":
            return None, None
        d = _clean_distance(s)
        return None, d
    m = _FRAG_DIST.match(s)
    if m:
        d = _clean_distance(m.group("num"))
        return None, d
    if kind == "distance" and _LABELLED_DIST_OK(s):
        # legacy behaviour kept for distance-tagged reads with a word prefix
        # ("Length: 215.11'", "East 237.16"): score_run.num takes the last number
        return None, s
    return None, None


def bearing_parts(raw):
    """(ns, deg, min|None, sec_text|None, ew) of a bearing string, or None."""
    s = normalize_marks(raw)
    for pat in (_HEAD, _HEAD_APOS):
        m = pat.match(s)
        if m:
            return ((m.group("ns") or "").upper(), int(m.group("d")),
                    int(m.group("m")) if m.group("m") is not None else None,
                    m.group("s"), (m.group("ew") or "").upper())
    return None


def _num_text(raw):
    return re.sub(r"[\s'′’,]|ft\.?|feet", "", str(raw), flags=re.I)


def distance_is_fragment(raw_x, raw_y):
    """True if distance text x is a truncated copy (prefix or suffix) of y."""
    x, y = _num_text(raw_x), _num_text(raw_y)
    return bool(x) and len(x) < len(y) and (y.startswith(x) or y.endswith(x))


def bearing_is_fragment(raw_x, raw_y):
    """True if bearing x says strictly less than bearing y about the same
    label: same N/S, degrees, minutes and a missing / truncated seconds or a
    dropped E/W."""
    px, py = bearing_parts(raw_x), bearing_parts(raw_y)
    if not px or not py or px == py:
        return False
    if px[:3] != py[:3]:
        return False
    sx, sy = px[3], py[3]
    sec_less = sx is None and sy is not None
    sec_prefix = sx is not None and sy is not None and sx != sy and sy.startswith(sx)
    sec_same = sx == sy
    ew_less = px[4] == "" and py[4] != ""
    if not (sec_less or sec_prefix or sec_same):
        return False
    return sec_less or sec_prefix or (sec_same and ew_less)


def drop_fragments(items, is_fragment, stride_tol):
    """items: [(pos, raw, value)].  Remove every item that is a fragment of a
    more complete item whose window is the same or adjacent (|dpos| <=
    stride_tol).  Complete reads are never removed; order is preserved."""
    keep = []
    for i, (pos, raw, v) in enumerate(items):
        gone = any(j != i and abs(pos - p2) <= stride_tol and is_fragment(raw, r2)
                   for j, (p2, r2, _) in enumerate(items))
        if not gone:
            keep.append((pos, raw, v))
    return keep
