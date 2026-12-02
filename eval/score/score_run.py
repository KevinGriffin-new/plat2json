#!/usr/bin/env python3
"""score_run.py - score one prepped plan run (shapes + labels).

License-free + self-validating: with NO external answer key (the GLO/NARA case)
it cross-checks the VLM-read labels against the plat2json geometry - a printed
distance should match a recovered segment length (after ratio-vote scale), and a
printed bearing should match a segment azimuth (mod 180). That agreement IS the
precision signal without a golden. If a key is given, it also reports recall.

    python score_run.py <slug> [--gt <key.json>]
      reads _sources/<slug>/{_plan_plat2json.json,_vlm_reads.json}
      key.json (optional): {"bearings_dms":[...], "distances_m":[...]} OR
                           {"gt_legs_m":[...]} (a DXF-derived key)

Run with any python (stdlib only).
"""
import argparse, json, math, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__))


_NS_RE = re.compile(r"(?<![A-Z])(NORTH|SOUTH|N|S)(?![A-Z])")
_EW_RE = re.compile(r"(?<![A-Z])(EAST|WEST|E|W)(?![A-Z])")
_DEG_GLYPH_RE = re.compile(r"[°º˚⁰]")
# Fallback when VLM transcribes a tiny degree circle as ' / ’ / ′ / ^ / d
# (e.g. "N 04'24'25", "104' 24'25"): requires at least D'M' plus either
# seconds or a cardinal letter, and valid DMS ranges.
_FALLBACK_DMS_RE = re.compile(
    r"^\s*(?P<pre>(?:NORTH|SOUTH|[NS])\.?\s*)?"
    r"(?P<deg>\d{1,3})\s*['’′^d]\s*"
    r"(?P<min>\d{1,2})\s*['’′]\s*"
    r"(?:(?P<sec>\d{1,2}(?:\.\d+)?)\s*[\"”″']?\s*)?"
    r"(?P<post>.*)$",
    re.IGNORECASE,
)
_FOOT_DIST_RE = re.compile(r"^\s*\d+(?:,\d{3})*\.\d+\s*['′]?\s*$")


def _parse_dms(s):
    """Parse a bearing string into (ang_deg, ns, ew) or None if not a bearing.

    N/S is matched strictly as a whole token before the degree separator; E/W
    strictly as a whole token after it so words like 'WEST' or 'MEASURED' never
    falsely match 'E'. Accepts °/º/˚/⁰ and unambiguous apostrophe-DMS strings
    where a low-res degree circle was read as "'" (e.g. "N 04'24'25").
    """
    s = str(s)
    m_deg = _DEG_GLYPH_RE.search(s)
    if m_deg:
        g = re.findall(r"\d+", s)
        if not g:
            return None
        ang = int(g[0]) + (int(g[1]) / 60 if len(g) > 1 else 0) + \
            (int(g[2]) / 3600 if len(g) > 2 else 0)
        pre = s[:m_deg.start()].upper()
        post = s[m_deg.end():].upper()
        m_ns = _NS_RE.search(pre)
        m_ew = _EW_RE.search(post)
        ns = m_ns.group(1)[0] if m_ns else None
        ew = m_ew.group(1)[0] if m_ew else None
        return ang, ns, ew

    m_fb = _FALLBACK_DMS_RE.match(s)
    if not m_fb:
        return None
    deg = int(m_fb.group("deg"))
    minutes = int(m_fb.group("min"))
    sec = float(m_fb.group("sec")) if m_fb.group("sec") is not None else None
    if deg > 360 or minutes >= 60 or (sec is not None and sec >= 60):
        return None
    pre = (m_fb.group("pre") or "").upper()
    post = (m_fb.group("post") or "").upper()
    m_ns = _NS_RE.search(pre)
    m_ew = _EW_RE.search(post)
    ns = m_ns.group(1)[0] if m_ns else None
    ew = m_ew.group(1)[0] if m_ew else None
    if sec is None and not (ns or ew):
        return None
    ang = deg + minutes / 60.0 + ((sec or 0.0) / 3600.0)
    return ang, ns, ew


def dms(s):
    """Tolerant bearing -> AZIMUTH degrees (0=N, cw). Requires a degree mark
    (or unambiguous D'M'S apostrophe-DMS). Handles quadrant bearings
    (N.88°52'W. -> 271.13), raw azimuths (98°15'), and degrees-only (90°).
    Quadrant is applied when a leading N/S and trailing E/W are present.
    Returns None if not a bearing."""
    parsed = _parse_dms(s)
    if parsed is None:
        return None
    ang, ns, ew = parsed
    if ns and ew:  # quadrant bearing -> azimuth
        if ns == "N" and ew == "E":
            return ang % 360
        if ns == "S" and ew == "E":
            return (180 - ang) % 360
        if ns == "S" and ew == "W":
            return (180 + ang) % 360
        return (360 - ang) % 360  # N..W
    return ang  # raw azimuth or degrees-only


def dms_cands(s):
    """Candidate azimuths for a *read* bearing, tolerant of a dropped quadrant
    letter. VLM reads frequently lose the trailing E/W (e.g. 'S 26°40'58"' with
    no 'E'); single-value dms() then falls through to the raw-azimuth branch and
    returns 26.7 instead of the quadrant azimuth 153.3, so a correct read never
    matches its quadrant golden. Here, when exactly one of {N/S, E/W} is present,
    we emit BOTH azimuths consistent with the known half and let the recall
    matcher accept either. Full quadrant -> 1 value (identical to dms); no
    quadrant at all -> the raw azimuth (unchanged). Only ever widens matching
    when a quadrant letter is genuinely absent, so a fully-specified read cannot
    be credited to the wrong quadrant."""
    parsed = _parse_dms(s)
    if parsed is None:
        return []
    ang, ns, ew = parsed
    qaz = {("N", "E"): ang, ("S", "E"): 180 - ang,
           ("S", "W"): 180 + ang, ("N", "W"): 360 - ang}
    if ns and ew:                       # fully specified -> single azimuth
        return [qaz[(ns, ew)] % 360]
    if ns or ew:                        # one half known -> two candidates
        NS = [ns] if ns else ["N", "S"]
        EW = [ew] if ew else ["E", "W"]
        return sorted({qaz[(a, b)] % 360 for a in NS for b in EW})
    return [ang % 360]                  # no quadrant: raw azimuth (unchanged)


def greedy_cands(truth, read_cands, tol, mod=True):
    """Recall matcher for candidate-valued reads. truth = golden azimuths (each a
    single value, from an authoritative fully-quadranted key); read_cands = list
    of per-read candidate-azimuth lists (from dms_cands). Mirrors greedy(): for
    each golden, consume the nearest still-unused read that has any candidate
    within tol. A read is consumed at most once, so recall <= len(truth)."""
    pool = [c for c in read_cands if c]
    used = [False] * len(pool)
    hit = 0
    for w in truth:
        bi, bd = None, tol
        for i, cands in enumerate(pool):
            if used[i]:
                continue
            for a in cands:
                d = abs(a - w)
                if mod:
                    d = min(d % 180, 180 - d % 180)
                if d <= bd:
                    bd, bi = d, i
        if bi is not None:
            used[bi] = True
            hit += 1
    return hit


def num(s):
    """Tolerant distance -> float. Handles feet/inch marks, integers, and a
    leading cardinal word ('East 237.16'). Skips illegible ('?') and curve
    params (R=, L.C.) which are not straight-leg lengths."""
    s = str(s)
    if "?" in s or re.search(r"R\s*=|L\.?\s*C|M\.?\s*S", s):
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", s.replace("'", " ").replace('"', " "))
    return float(nums[-1]) if nums else None


def seglens(lines):
    return [math.hypot(L[2] - L[0], L[3] - L[1]) for L in lines]


def segaz(lines, y_down=False):
    """Survey azimuth mod 180 of each [x0, y0, x1, y1, ...] segment.
    Default expects Y-up (north-up) world coordinates from plat2json.py; pass
    y_down=True for raw Y-down PDF page coordinates."""
    sign = -1.0 if y_down else 1.0
    return [math.degrees(math.atan2(L[2] - L[0], sign * (L[3] - L[1]))) % 180
            for L in lines]


def greedy(reads, truth, tol, mod=False):
    pool, hit = list(truth), 0
    for r in reads:
        bi, bd = None, tol
        for i, g in enumerate(pool):
            d = abs(g - r)
            if mod:
                d = min(d % 180, 180 - d % 180)
            if d <= bd:
                bd, bi = d, i
        if bi is not None:
            hit += 1; pool.pop(bi)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug"); ap.add_argument("--gt", default=None)
    a = ap.parse_args()
    base = os.path.join(HERE, "_sources", a.slug)
    plan_path = os.path.join(base, "_plan_plat2json.json")
    reads_path = os.path.join(base, "_vlm_reads.json")
    # Guard inputs: a missing/short prep or geometry step for this slug must
    # produce an explicit, greppable NA line -- not an uncaught exception that
    # prints nothing and gets recorded as a bogus NA (or, worse, masks a real 0).
    missing = [p for p in (plan_path, reads_path) if not os.path.exists(p)]
    if missing:
        print(f"[{a.slug}] no prepped source ({', '.join(os.path.basename(m) for m in missing)})")
        if a.gt:
            print("  bearing recall: NA (no prepped source)")
            print("  distance recall: NA (no prepped source)")
        return
    try:
        plat = json.load(open(plan_path, encoding="utf-8"))
        reads = json.load(open(reads_path, encoding="utf-8"))
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[{a.slug}] unreadable prepped source: {e}")
        if a.gt:
            print("  bearing recall: NA (bad prepped source)")
            print("  distance recall: NA (bad prepped source)")
        return
    lines = plat.get("lines", [])

    # gate by 'kind' when present so a bearing's digits aren't read as a distance
    def is_b(x):
        return x.get("kind", "") == "bearing" or ("kind" not in x and dms(x["raw"]) is not None)

    def is_d(x):
        if x.get("kind", "") == "distance":
            return True
        raw = str(x.get("raw", ""))
        if "kind" not in x and num(raw) is not None:
            return True
        # Rescue foot-marked decimal distances (e.g. "140.22'") the VLM
        # mistagged as "bearing" because of the trailing prime.
        return (x.get("kind", "") == "bearing" and dms(raw) is None
                and bool(_FOOT_DIST_RE.match(raw)))

    vb = sorted({round(dms(x["raw"]), 5) for x in reads if is_b(x) and dms(x["raw"]) is not None})
    # quadrant-tolerant candidate azimuths per read bearing (for recall vs key)
    vb_cands = [dms_cands(x["raw"]) for x in reads if is_b(x) and dms(x["raw"]) is not None]
    vd = sorted({round(num(x["raw"]), 3) for x in reads if is_d(x) and num(x["raw"]) is not None})
    frag = [x["raw"] for x in reads
            if (is_b(x) and not is_d(x) and dms(x["raw"]) is None)
            or (is_d(x) and num(x["raw"]) is None)]
    print(f"[{a.slug}] VLM: {len(vb)} complete bearings, {len(vd)} distances, "
          f"{len(frag)} fragments  | plat2json {len(lines)} segments")

    # ---- self-check: labels vs geometry (no key needed) ----
    y_down = bool(plat.get("y_down")) or plat.get("coords") == "y-down"
    gaz, gd = segaz(lines, y_down=y_down), sorted(seglens(lines), reverse=True)
    if vd and gd:
        K = min(8, len(vd), len(gd))
        scale = statistics.median(sorted(vd, reverse=True)[k] / gd[k] for k in range(K))
        gd_s = [d * scale for d in gd]
        bh = greedy(vb, gaz, 0.05, mod=True)
        dh = greedy(vd, gd_s, 0.2)
        print(f"  self-check vs geometry (scale x{scale:.4f}): "
              f"bearings {bh}/{len(vb)} match a segment azimuth (<=3'); "
              f"distances {dh}/{len(vd)} match a segment length (<=0.2m)")

    # ---- recall vs external key (optional) ----
    if a.gt and os.path.exists(a.gt):
        key = json.load(open(a.gt, encoding="utf-8"))
        # key bearings may be quadrant strings ("bearings_dms") or already
        # azimuths ("bearings_az", as ocr_fieldnotes.py emits)
        gtb = sorted({round(v, 5) for s in key.get("bearings_dms", [])
                      if (v := dms(s)) is not None})
        if not gtb and key.get("bearings_az"):
            gtb = sorted({round(float(x), 5) for x in key["bearings_az"]})
        gtd = sorted({round(float(d), 3) for d in
                      (key.get("distances_m") or key.get("gt_legs_m") or [])})
        if gtb:
            # golden bearings are authoritative & fully quadranted -> match each
            # against quadrant-tolerant read candidates (recovers reads whose
            # trailing E/W the VLM dropped). strict= the old single-value recall,
            # printed alongside so the delta is auditable.
            rec_strict = greedy(gtb, vb, 0.05, mod=True)
            rec = greedy_cands(gtb, vb_cands, 0.05, mod=True)
            print(f"  bearing recall: {rec}/{len(gtb)}"
                  + (f"  (strict {rec_strict}/{len(gtb)})" if rec != rec_strict else ""))
        if gtd:
            print(f"  distance recall: {greedy(gtd, vd, 0.2)}/{len(gtd)}")


if __name__ == "__main__":
    main()
