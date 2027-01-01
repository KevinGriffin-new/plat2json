#!/usr/bin/env python3
"""cogo_assemble.py - assemble ASSOCIATED reads into a validated plan JSON.

The production step after the wave-8 association study: consume a sheet's
segment geometry (_assoc_key.json) and its per-segment VLM reads
(_assoc_reads.json - crop name IS the association) and emit plan-JSON v2:
COGO courses (bearing + distance bound to a segment), a sheet-consistency
report, and the traverse-closure self-check.

Validation layers (each one catches a different lie):
  1. rotation fit  - every read bearing implies a sheet-north rotation vs its
     segment's axis; a single theta must explain them all. Outliers = a misread
     bearing OR a wrong association; either way, flagged.
  2. scale fit     - on single-course chains the printed distance / chain
     length gives the sheet scale; a robust median must explain them all.
  3. ring closure  - where full courses chain end-to-end into a closed ring,
     the courses are summed as vectors: linear misclosure / perimeter is the
     surveyor's precision ratio. Beyond tolerance -> the sheet is flagged for
     a human read. Closure is what turns high recall into a drawing you can
     trust - provably right or explicitly flagged.

Output is consumed by import_plan_json (TeeJay-Survey-MCP / civil3d-mcp) and,
via the back-compat "lines" block, by Open CAD Studio's LS_IMPORTPLAN.

    python cogo_assemble.py --key <_assoc_key.json> --reads <_assoc_reads.json>
        [--unit ft] [--crop-w 1100] [--crop-overlap 200]
        [--bearing-tol 0.5] [--dist-tol 0.05] [--links links.json]
        [--out plan.json]

Stdlib only.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "eval", "score"))
import score_run  # dms / dms_cands / num - the same matching rules as the eval
import read_parse  # split bearing+distance reads, drop window-boundary fragments

# needs_human fires when more than this fraction of an assembly's courses carry
# any flag (partial_course, bearing_residual_*, distance_vs_length_*).  See
# docs/needs-human-threshold.md for how the value was chosen (dev data only).
FLAGGED_COURSE_FRACTION_MAX = 0.50


def wrap180(a):
    return (a + 90) % 180 - 90


def wrap360(a):
    return (a + 180) % 360 - 180


def seg_axis_az(x0, y0, x1, y1):
    """Segment axis as a survey azimuth mod 180 (page pts, y-down, north=up)."""
    return math.degrees(math.atan2(x1 - x0, -(y1 - y0))) % 180


def edge_walk_az(edges, nodes, ei, fwd):
    """Travel azimuth (0-360, page pts y-down) of edge ei walked in fwd sense."""
    e = edges[ei]
    x0, y0 = nodes[e["a"] if fwd else e["b"]]
    x1, y1 = nodes[e["b"] if fwd else e["a"]]
    return math.degrees(math.atan2(x1 - x0, -(y1 - y0))) % 360


def _bearing_matches(raw_a, val_a, raw_b, val_b, tol):
    """True if two bearing reads agree (including when one dropped E/W)."""
    if abs(val_a - val_b) <= tol:
        return True
    ca = score_run.dms_cands(raw_a) or [val_a]
    cb = score_run.dms_cands(raw_b) or [val_b]
    for a in ca:
        for b in cb:
            d = abs(a - b) % 360.0
            if min(d, 360.0 - d) <= tol:
                return True
    return False


def collect_courses(key, reads, crop_w, crop_ov):
    """Per-segment reads -> deduped bearings/distances with window positions.

    Deduplicates values repeated across adjacent overlapping windows (within
    one window stride), NOT across the whole chain — subdivision lots
    legitimately repeat identical distances (e.g. 50.00' x N) along one chain.
    """
    per_seg = {}
    step = max(1.0, crop_w - crop_ov)
    for name, items in reads.items():
        try:
            _, seg_s, w_s = name.split("_")
            seg, win = int(seg_s), int(w_s.lstrip("w"))
        except ValueError:
            continue
        for it in items:
            # Classify by CONTENT, not the VLM's "kind" tag: a bearing string
            # often carries the distance ('N37° 35\' 20"E 140.24\''), and a
            # tagged-"bearing" read may be only a distance (or a fragment).
            b_raw, d_raw = read_parse.split_bearing_distance(
                it.get("raw", ""), it.get("kind"))
            if b_raw:
                az = score_run.dms(b_raw)
                if az is not None:
                    per_seg.setdefault(seg, {"b": [], "d": []})["b"].append(
                        (win * step, b_raw, az))
            if d_raw:
                v = score_run.num(d_raw)
                if v is not None:
                    per_seg.setdefault(seg, {"b": [], "d": []})["d"].append(
                        (win * step, d_raw, v))
    # Deduplicate only within one window stride (adjacent overlapping windows).
    stride_tol = step + 1e-6
    for seg, bd in per_seg.items():
        # Window boundaries cut labels: drop a read that is a truncated copy of
        # a more complete read in the same / adjacent window BEFORE dedupe, so
        # "637" / "62" / "N00°04'" never become candidates next to "637.09'" /
        # "628.59'" / "N00°04'51\"W".
        bd["b"] = read_parse.drop_fragments(
            sorted(bd["b"]), read_parse.bearing_is_fragment, stride_tol)
        bd["d"] = read_parse.drop_fragments(
            sorted(bd["d"]), read_parse.distance_is_fragment, stride_tol)
        # Bearings: prefer full-quadrant read over dropped-E/W read when both
        # appear in overlapping windows.
        uniq_b = []
        for pos, raw, v in sorted(bd["b"]):
            n_cands = len(score_run.dms_cands(raw)) or 99
            matched_idx = None
            for idx, (upos, uraw, uv) in enumerate(uniq_b):
                if abs(pos - upos) <= stride_tol and _bearing_matches(raw, v, uraw, uv, 0.01):
                    matched_idx = idx
                    break
            if matched_idx is None:
                uniq_b.append((pos, raw, v))
            else:
                prev_cands = len(score_run.dms_cands(uniq_b[matched_idx][1])) or 99
                if n_cands < prev_cands:
                    uniq_b[matched_idx] = (uniq_b[matched_idx][0], raw, v)
        bd["b"] = uniq_b

        uniq_d = []
        for pos, raw, v in sorted(bd["d"]):
            if not any(abs(pos - u[0]) <= stride_tol and abs(v - u[2]) <= 0.005
                       for u in uniq_d):
                uniq_d.append((pos, raw, v))
        bd["d"] = uniq_d
    return per_seg


def fit_rotation(per_seg, segs, inlier_tol=1.0):
    """One sheet rotation theta (mod 180) that explains bearing-vs-axis
    residuals; RANSAC-lite: best inlier count, then median of inliers.
    Prefers fully-specified (unambiguous) bearings so dropped-E/W reads do not
    pollute the sheet rotation fit."""
    unambig, all_res = [], []
    for seg, bd in per_seg.items():
        if seg >= len(segs):
            continue
        ax = seg_axis_az(*segs[seg])
        for _, raw, az in bd["b"]:
            cands = score_run.dms_cands(raw)
            r = wrap180(az - ax)
            all_res.append(r)
            if len(cands) == 1:
                unambig.append(wrap180(cands[0] - ax))
    res = unambig if unambig else all_res
    if not res:
        return 0.0, 0, 0
    best_theta, best_n = 0.0, -1
    for cand in res:
        n = sum(1 for r in res if abs(wrap180(r - cand)) <= inlier_tol)
        if n > best_n:
            best_n, best_theta = n, cand
    inl = sorted(wrap180(r - best_theta) for r in res
                 if abs(wrap180(r - best_theta)) <= inlier_tol)
    theta = wrap180(best_theta + inl[len(inl) // 2]) if inl else best_theta
    return theta, best_n, len(res)


def fit_scale(per_seg, segs):
    """ft-per-pt from single-course chains (printed distance / chain length)."""
    cands = []
    for seg, bd in per_seg.items():
        if seg >= len(segs):
            continue
        if len(bd["d"]) == 1:
            x0, y0, x1, y1 = segs[seg]
            L = math.hypot(x1 - x0, y1 - y0)
            if L > 1:
                cands.append(bd["d"][0][2] / L)
    if not cands:
        return None, 0
    cands.sort()
    return cands[len(cands) // 2], len(cands)


def pair_bd(bd, max_gap=None):
    """Pair a chain's bearings with its distances by WINDOW POSITION (a
    course's two labels stack at the same spot), not by list index.
    When max_gap is provided, bearings and distances farther apart than
    max_gap are left unpaired as partial courses."""
    bs, ds = list(bd["b"]), list(bd["d"])
    pairs, used = [], set()
    limit = float("inf") if max_gap is None else float(max_gap)
    for b in bs:
        best_j, best_gap = None, limit
        for j, d in enumerate(ds):
            if j in used:
                continue
            gap = abs(b[0] - d[0])
            if gap <= best_gap and (best_j is None or gap < best_gap):
                best_gap, best_j = gap, j
        if best_j is not None:
            used.add(best_j)
            pairs.append((b, ds[best_j]))
        else:
            pairs.append((b, None))
    pairs.extend((None, d) for j, d in enumerate(ds) if j not in used)
    return pairs


def assign_courses_to_edges(per_chain, edges, scale, halfwin):
    """Bind courses to atomic edges by MONOTONE 1:1 alignment per chain.

    Label order along a chain equals edge order, so this is a sequence
    alignment, not independent nearest-matching — which mattered: subdivision
    lots repeat identical printed widths (50.00' × N), so independent
    best-length matching resolved its ties by iteration order and stacked
    several courses on one edge while its look-alike neighbours starved
    (38/54 quad faces with zero courses despite full crop coverage).

    Edit-distance DP per chain: each course is either assigned to the next
    unused edge in order (cost = position offset + printed-distance vs
    scale×edge-length mismatch), or dropped at fixed cost; edges may be
    skipped freely. At most one course lands on any edge."""
    edges_by_chain = {}
    for ei, e in enumerate(edges):
        edges_by_chain.setdefault(e["chain"], []).append(ei)
    per_edge = {}
    DROP = 3.0
    for chain, bd in per_chain.items():
        eis = sorted(edges_by_chain.get(chain, []),
                     key=lambda ei: edges[ei]["t0"])
        if not eis:
            continue
        pairs = sorted(pair_bd(bd, max_gap=halfwin * 2.0),
                       key=lambda p: (p[0] or p[1])[0])
        n, m = len(pairs), len(eis)
        if not n:
            continue

        def cost(p, ei):
            b, d = p
            pos = (b or d)[0] + halfwin      # window start -> label center
            e = edges[ei]
            mid = (e["t0"] + e["t1"]) / 2
            elen = e["t1"] - e["t0"]
            c = min(abs(pos - mid) / max(halfwin, 1.0), 2.5)
            if d is not None and scale and elen > 0:
                rel = abs(d[2] - scale * elen) / max(d[2], 1e-9)
                c += min(rel * 10.0, 3.0)    # 10% length mismatch = +1.0
            return c

        INF = float("inf")
        g = [[INF] * (m + 1) for _ in range(n + 1)]
        bk = [[None] * (m + 1) for _ in range(n + 1)]
        for j in range(m + 1):
            g[0][j] = 0.0
        for i in range(1, n + 1):
            for j in range(m + 1):
                if j > 0 and g[i][j - 1] < g[i][j]:
                    g[i][j] = g[i][j - 1]
                    bk[i][j] = "skip"
                if g[i - 1][j] + DROP < g[i][j]:
                    g[i][j] = g[i - 1][j] + DROP
                    bk[i][j] = "drop"
                if j > 0:
                    c = g[i - 1][j - 1] + cost(pairs[i - 1], eis[j - 1])
                    if c < g[i][j]:
                        g[i][j] = c
                        bk[i][j] = "take"
        i, j = n, m
        while i > 0:
            move = bk[i][j]
            if move == "skip":
                j -= 1
            elif move == "drop":
                i -= 1
            else:
                per_edge.setdefault(eis[j - 1], []).append(pairs[i - 1])
                i -= 1
                j -= 1
    return per_edge


def ew_hints(per_seg):
    """Sheet-wide hints for reads whose trailing E/W was dropped: a bearing that
    is read COMPLETE somewhere on the sheet ('N 89°54'51" W') supplies the
    missing letter for an incomplete copy of the same numbers ('N 89°54'51"'),
    but only when every complete copy agrees.  Without this the choice between
    the two candidate quadrants is a coin flip on the sheet rotation estimate
    for a near-axis line."""
    seen = {}
    for bd in per_seg.values():
        for _, raw, _ in bd["b"]:
            p = read_parse.bearing_parts(raw)
            if p and p[0] and p[4]:
                seen.setdefault(p[:4], set()).add(p[4])
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def build_courses(per_edge, edges, nodes, theta, scale, b_tol, d_tol, hints=None):
    """Edge-bound course dicts: resolve travel direction (and any dropped
    trailing E/W via dms_cands) from the bearing against the EDGE axis + theta;
    flag residual outliers. `seg` indexes plan lines (= planarized edges),
    keeping the consumer contract unchanged."""
    courses = []
    for ei in sorted(per_edge):
        e = edges[ei]
        ax, ay = nodes[e["a"]]
        bx, by = nodes[e["b"]]
        L = math.hypot(bx - ax, by - ay)
        for b, d in per_edge[ei]:
            c = {"seg": ei,
                 "px": [round(ax, 2), round(ay, 2), round(bx, 2), round(by, 2)],
                 "flags": []}
            if b:
                _, raw, az = b
                c["bearing"] = raw
                fwd = math.degrees(math.atan2(bx - ax, -(by - ay))) % 360
                eff = raw
                p = read_parse.bearing_parts(raw)
                if hints and p and p[0] and not p[4] and p[:4] in hints:
                    eff = raw.rstrip() + hints[p[:4]]     # dropped E/W, known elsewhere
                az_cands = score_run.dms_cands(eff) or [az]
                cands = [
                    (abs(wrap360(cand_az - ((fwd + (0 if s == 1 else 180) + theta) % 360))),
                     s, cand_az)
                    for cand_az in az_cands
                    for s in (+1, -1)
                ]
                resid, sense, resolved_az = min(cands)
                c["azimuth"] = round(resolved_az, 4)
                c["sense"] = sense
                if resid > b_tol:
                    c["flags"].append(f"bearing_residual_{resid:.2f}deg")
            if d:
                _, raw, v = d
                c["distance"] = v
                c["distance_raw"] = raw
                if scale and L > 0:
                    err = abs(v - scale * L) / max(v, 1e-9)
                    if err > d_tol:
                        c["flags"].append(f"distance_vs_length_{err*100:.1f}pct")
            if not b or not d:
                c["flags"].append("partial_course")
            courses.append(c)
    return courses


def planarize(segs, tol=4.0):
    """Split the chained segments at X-crossings and T-junctions into the
    atomic edges of a planar arrangement. Lot corners on a plat are mostly
    T-nodes (one lot's side ends against the interior of a neighbour's merged
    collinear chain), so whole-chain endpoints never meet and no polygon can
    be walked — this is the step that makes faces (= lots) exist at all.

    Returns (nodes, edges): nodes = [(x, y)] cluster centers; edges = dicts
    {a, b (node ids), chain (parent seg index), t0, t1 (pt along the chain)}.
    """
    cuts = []
    geo = []
    for x0, y0, x1, y1 in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        geo.append((x0, y0, x1, y1, L))
        cuts.append({0.0, L})

    for i in range(len(segs)):
        xi0, yi0, xi1, yi1, Li = geo[i]
        if Li <= 1e-9:
            continue
        rix, riy = xi1 - xi0, yi1 - yi0
        for j in range(i + 1, len(segs)):
            xj0, yj0, xj1, yj1, Lj = geo[j]
            if Lj <= 1e-9:
                continue
            sjx, sjy = xj1 - xj0, yj1 - yj0
            den = rix * sjy - riy * sjx
            if abs(den) > 1e-9:
                # X-crossing (or endpoint touch) via the line-line solve
                qpx, qpy = xj0 - xi0, yj0 - yi0
                t = (qpx * sjy - qpy * sjx) / den   # fraction along i
                u = (qpx * riy - qpy * rix) / den   # fraction along j
                if (-tol / Li <= t <= 1 + tol / Li
                        and -tol / Lj <= u <= 1 + tol / Lj):
                    cuts[i].add(min(max(t * Li, 0.0), Li))
                    cuts[j].add(min(max(u * Lj, 0.0), Lj))
                    continue
            # T-junction with a gap: an endpoint of one chain stopping just
            # short of the other's interior (dash gaps / stroke width)
            for (px, py), (ax0, ay0, rx, ry, La, k) in (
                ((xj0, yj0), (xi0, yi0, rix, riy, Li, i)),
                ((xj1, yj1), (xi0, yi0, rix, riy, Li, i)),
                ((xi0, yi0), (xj0, yj0, sjx, sjy, Lj, j)),
                ((xi1, yi1), (xj0, yj0, sjx, sjy, Lj, j)),
            ):
                if La <= 1e-9:
                    continue
                tt = ((px - ax0) * rx + (py - ay0) * ry) / (La * La)
                if 0.0 < tt < 1.0:
                    qx, qy = ax0 + tt * rx, ay0 + tt * ry
                    if math.hypot(px - qx, py - qy) <= tol:
                        cuts[k].add(tt * La)

    # cluster all cut points into nodes (grid hash, tol radius)
    nodes, grid = [], {}

    def node_id(x, y):
        cx, cy = int(x // tol), int(y // tol)
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for ni in grid.get((gx, gy), ()):
                    nx, ny = nodes[ni]
                    if math.hypot(x - nx, y - ny) <= tol:
                        return ni
        nodes.append((x, y))
        grid.setdefault((cx, cy), []).append(len(nodes) - 1)
        return len(nodes) - 1

    edges, seen_edges = [], set()
    for i, (x0, y0, x1, y1, L) in enumerate(geo):
        if L <= 1e-9:
            continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        ts = sorted(cuts[i])
        merged = [ts[0]]
        for t in ts[1:]:
            if t - merged[-1] > tol:
                merged.append(t)
        for t0, t1 in zip(merged, merged[1:]):
            a = node_id(x0 + t0 * ux, y0 + t0 * uy)
            b = node_id(x0 + t1 * ux, y0 + t1 * uy)
            ek = (a, b) if a < b else (b, a)
            if a != b and ek not in seen_edges:
                seen_edges.add(ek)
                edges.append({"a": a, "b": b, "chain": i,
                              "t0": t0, "t1": t1})
    return nodes, edges


def extract_faces(nodes, edges):
    """Faces of the planar graph via the angular (next-clockwise) walk.
    Returns faces as lists of (edge_idx, forward_bool); the unbounded outer
    face (largest |area|) and degenerate slivers are dropped."""
    out = {}
    for ei, e in enumerate(edges):
        ax, ay = nodes[e["a"]]
        bx, by = nodes[e["b"]]
        ang_ab = math.atan2(by - ay, bx - ax)
        ang_ba = math.atan2(ay - by, ax - bx)
        out.setdefault(e["a"], []).append((ang_ab, ei, True))
        out.setdefault(e["b"], []).append((ang_ba, ei, False))
    for v in out.values():
        v.sort()

    def next_he(ei, fwd):
        e = edges[ei]
        v = e["b"] if fwd else e["a"]
        back = (ei, not fwd)
        ring = out[v]
        k = next(i for i, (_, e2, f2) in enumerate(ring)
                 if (e2, f2) == back)
        _, ne, nf = ring[(k - 1) % len(ring)]   # next clockwise
        return ne, nf

    faces, seen = [], set()
    for ei in range(len(edges)):
        for fwd in (True, False):
            if (ei, fwd) in seen:
                continue
            cyc, cur = [], (ei, fwd)
            while cur not in seen:
                seen.add(cur)
                cyc.append(cur)
                cur = next_he(*cur)
            if cur == (ei, fwd) and len(cyc) >= 3:
                faces.append(cyc)

    def area(cyc):
        s = 0.0
        for e2, f2 in cyc:
            e = edges[e2]
            (ax, ay) = nodes[e["a"] if f2 else e["b"]]
            (bx, by) = nodes[e["b"] if f2 else e["a"]]
            s += ax * by - bx * ay
        return s / 2.0

    scored = [(area(c), c) for c in faces if abs(area(c)) > 25.0]  # no slivers
    if not scored:
        return []
    # Interior and outer faces get opposite orientation signs under a fixed
    # traversal rule — and every component's outer face shares the same sign,
    # so sign-filtering also handles disconnected linework correctly.
    outer_sign = math.copysign(1.0, max(scored, key=lambda sc: abs(sc[0]))[0])
    return [c for a, c in scored if math.copysign(1.0, a) != outer_sign]


def _circ_median_180(residuals, inlier_tol=1.5):
    """RANSAC-lite circular median mod 180 (same trick as fit_rotation)."""
    if not residuals:
        return 0.0
    best, best_n = residuals[0], -1
    for cand in residuals:
        n = sum(1 for r in residuals if abs(wrap180(r - cand)) <= inlier_tol)
        if n > best_n:
            best_n, best = n, cand
    inl = sorted(wrap180(r - best) for r in residuals
                 if abs(wrap180(r - best)) <= inlier_tol)
    return wrap180(best + inl[len(inl) // 2]) if inl else best


def close_faces(faces, edges, nodes, courses):
    """Traverse-closure per FACE of the planar arrangement (faces = lots).

    CLOSURE IS THE ARBITER: courses flagged only for a bearing/distance
    residual still participate (the global rotation fit that flagged them can
    itself be wrong on a mixed sheet); a face that closes vindicates its
    members, and its residual flags are cleared. Each leg's travel direction
    is resolved against the face's OWN walk (per-ring rotation fit), not the
    global theta. Returns (rings, faces_fully_coursed)."""
    by_edge = {}
    for c in courses:
        if "azimuth" in c and "distance" in c \
                and not any(f.startswith("partial") for f in c["flags"]):
            by_edge.setdefault(c["seg"], c)

    rings, n_full = [], 0
    for face in faces:
        if any(ei not in by_edge for ei, _ in face):
            continue                     # a leg has no readable course
        n_full += 1
        # consumers anchor the ring at its first edge's `a` node and walk
        # forward — rotate the cycle so leg 0 is traversed forward
        k = next((i for i, (_, fwd) in enumerate(face) if fwd), 0)
        face = face[k:] + face[:k]
        res = [wrap180(by_edge[ei]["azimuth"] - edge_walk_az(edges, nodes, ei, fwd))
               for ei, fwd in face]
        theta_ring = _circ_median_180(res)
        dx = dy = per = 0.0
        senses = []
        for ei, fwd in face:
            c = by_edge[ei]
            want = (edge_walk_az(edges, nodes, ei, fwd) + theta_ring) % 360
            az = c["azimuth"]
            if abs(wrap360(az - want)) > 90:
                az = (az + 180) % 360
            senses.append(1 if abs(az - c["azimuth"]) < 1e-9 else -1)
            a = math.radians(az)
            dx += c["distance"] * math.sin(a)
            dy += c["distance"] * math.cos(a)
            per += c["distance"]
        mis = math.hypot(dx, dy)
        rings.append({
            "segs": [ei for ei, _ in face],
            "senses": senses,
            "legs": len(face),
            "perimeter": round(per, 2),
            "misclosure": round(mis, 3),
            "theta_ring": round(theta_ring, 4),
            "precision": f"1:{int(per / mis)}" if mis > 1e-6 else "exact",
        })
        # a PASSING face vindicates its members: clear residual flags without
        # mutating shared course["sense"] (adjacent lots traverse a shared edge
        # in opposite directions; per-ring senses live on ring["senses"]).
        ratio = mis / per if per else 1.0
        if ratio <= 1e-4 or mis <= 0.05:
            for ei, _ in face:
                c = by_edge[ei]
                c["flags"] = [f for f in c["flags"]
                              if not (f.startswith("bearing_residual")
                                      or f.startswith("distance_vs_length"))]
    return rings, n_full


def needs_human_reasons(n_courses, n_flagged, n_faces, faces_full, bad_rings,
                        bad_links, n_inliers, n_bearings,
                        flagged_max=FLAGGED_COURSE_FRACTION_MAX):
    """Why (if at all) a human must check this assembly.  An empty list means
    every face closed within tolerance and the reads were mostly clean.

    Fires on ANY of: no courses read; no closed face found; any face not fully
    coursed (so its traverse cannot close); a ring / link beyond tolerance; a
    poor sheet-rotation fit; or a flagged-course fraction above
    ``flagged_max``.  The closure test alone was not enough: a sheet with zero
    closed rings and 53/54 flagged courses reported needs_human=False because
    nothing was *measured* to misclose."""
    reasons = []
    if n_courses == 0:
        reasons.append("no_courses_read")
    if n_faces == 0:
        reasons.append("no_faces_found")
    elif faces_full < n_faces:
        reasons.append(f"faces_not_fully_coursed:{faces_full}/{n_faces}")
    if bad_rings:
        reasons.append(f"rings_beyond_tolerance:{bad_rings}")
    if bad_links:
        reasons.append(f"links_beyond_tolerance:{bad_links}")
    if n_bearings > 0 and n_inliers / n_bearings < 0.7:
        reasons.append(f"rotation_inliers_low:{n_inliers}/{n_bearings}")
    if n_courses and n_flagged / n_courses > flagged_max:
        reasons.append(
            f"flagged_courses:{n_flagged}/{n_courses}>{flagged_max:.0%}")
    return reasons


def validate_links(links, edges, nodes, courses, theta):
    """Forward-compute optional paths between independently known controls.

    A link is {id, start_EN, end_EN, segs:[{edge, forward}]}.  The controls
    must be in the course bearing/distance coordinate system; traced endpoints
    are not controls and only provide another geometry-fit check.  Links never
    adjust courses or clear flags: they are evidence about the read.
    """
    by_edge = {}
    for c in courses:
        if "azimuth" in c and "distance" in c \
                and not any(f.startswith("partial") for f in c["flags"]):
            by_edge.setdefault(c["seg"], []).append(c)

    reports = []
    for index, link in enumerate(links):
        report = {"id": str(link.get("id", index))} if isinstance(link, dict) \
            else {"id": str(index)}
        try:
            if not isinstance(link, dict):
                raise ValueError("each link must be an object")
            start = [float(v) for v in link["start_EN"]]
            end = [float(v) for v in link["end_EN"]]
            legs = link["segs"]
            if len(start) != 2 or len(end) != 2 or not legs:
                raise ValueError("start_EN, end_EN, and a non-empty segs list are required")
            if any(not isinstance(leg, dict) or "edge" not in leg
                   or not isinstance(leg.get("forward"), bool) for leg in legs):
                raise ValueError("each seg needs an edge and boolean forward")
        except (KeyError, TypeError, ValueError) as exc:
            report.update(status="not_evaluable", reason=str(exc))
            reports.append(report)
            continue

        selected, invalid = [], []
        for leg in legs:
            ei = leg["edge"]
            if not isinstance(ei, int) or ei < 0 or ei >= len(edges):
                invalid.append(f"invalid_edge_{ei}")
            elif len(by_edge.get(ei, [])) != 1:
                invalid.append(f"edge_{ei}_needs_one_complete_course")
            else:
                selected.append((ei, leg["forward"], by_edge[ei][0]))
        if invalid:
            report.update(status="not_evaluable", reason="; ".join(invalid))
            reports.append(report)
            continue

        de = dn = length = 0.0
        for ei, forward, course in selected:
            az = course["azimuth"]
            expected = (edge_walk_az(edges, nodes, ei, forward) + theta) % 360
            if abs(wrap360(az - expected)) > 90:
                az = (az + 180) % 360
            rad = math.radians(az)
            de += course["distance"] * math.sin(rad)
            dn += course["distance"] * math.cos(rad)
            length += course["distance"]
        residual_e = start[0] + de - end[0]
        residual_n = start[1] + dn - end[1]
        misclosure = math.hypot(residual_e, residual_n)
        ratio = misclosure / length if length else 1.0
        report.update({
            "status": "evaluated",
            "segs": [ei for ei, _, _ in selected],
            "legs": len(selected),
            "length": round(length, 2),
            "computed_end_EN": [round(start[0] + de, 3), round(start[1] + dn, 3)],
            "residual_EN": [round(residual_e, 3), round(residual_n, 3)],
            "misclosure": round(misclosure, 3),
            "precision": f"1:{int(length / misclosure)}" if misclosure > 1e-6 else "exact",
            "beyond_tolerance": misclosure > 0.02 * math.sqrt(len(selected))
            and ratio > 1e-4,
        })
        reports.append(report)
    return reports


def to_world_lines(nodes, edges, scale=None, page_height_pt=None,
                   layer="PROPERTY_LINE"):
    """Convert Y-down PDF-point nodes/edges to north-up world-unit plan-JSON
    lines `[x1, y1, x2, y2, LAYER]` matching plat2json.py / LS_IMPORTPLAN."""
    y_ref = float(page_height_pt) if page_height_pt is not None \
        else max((y for _, y in nodes), default=0.0)
    s = float(scale) if scale else 1.0
    out = []
    for e in edges:
        ax, ay = nodes[e["a"]]
        bx, by = nodes[e["b"]]
        out.append([
            round(ax * s, 4), round((y_ref - ay) * s, 4),
            round(bx * s, 4), round((y_ref - by) * s, 4),
            layer,
        ])
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="_assoc_key.json (geometry)")
    ap.add_argument("--reads", required=True, help="_assoc_reads.json (VLM)")
    ap.add_argument("--unit", default="ft")
    ap.add_argument("--crop-w", type=int, default=1100)
    ap.add_argument("--crop-overlap", type=int, default=200)
    ap.add_argument("--bearing-tol", type=float, default=0.5,
                    help="flag course when |bearing - (axis+theta)| exceeds (deg)")
    ap.add_argument("--dist-tol", type=float, default=0.05,
                    help="flag course when |dist - scale*len|/dist exceeds")
    ap.add_argument("--links", default=None,
                    help="optional JSON links between independent known controls")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    key = json.load(open(a.key, encoding="utf-8"))
    reads = json.load(open(a.reads, encoding="utf-8"))
    links_data = json.load(open(a.links, encoding="utf-8")) if a.links else []
    links = links_data.get("links", []) if isinstance(links_data, dict) else links_data
    if not isinstance(links, list):
        raise ValueError("--links must contain a list or an object with a links list")
    segs = [tuple(s) for s in key["segments"]]
    px_per_pt = key.get("dpi", 400) / 72.0
    # crop coords are px at dpi; window step must land in pt like the segments
    crop_w_pt = a.crop_w / px_per_pt
    per_seg = collect_courses(key, reads, crop_w_pt, a.crop_overlap / px_per_pt)

    planar = key.get("planar")
    if planar:
        # EDGE-CROP mode: the stage phase already planarized and cropped one
        # strip per atomic edge, so the crop index IS the edge id — no
        # assignment step, association is true by construction.
        nodes = [tuple(p) for p in planar["nodes"]]
        edges = planar["edges"]
        geom = [(*nodes[e["a"]], *nodes[e["b"]]) for e in edges]
        theta, n_in, n_b = fit_rotation(per_seg, geom)
        scale, n_s = fit_scale(per_seg, geom)
        per_edge = {ei: pair_bd(bd, max_gap=crop_w_pt)
                    for ei, bd in per_seg.items() if ei < len(edges)}
    else:
        theta, n_in, n_b = fit_rotation(per_seg, segs)
        scale, n_s = fit_scale(per_seg, segs)
        # planarize here: chains -> atomic edges at X/T junctions
        nodes, edges = planarize(segs)
        halfwin = crop_w_pt / 2.0
        per_edge = assign_courses_to_edges(per_seg, edges, scale, halfwin)
    faces = extract_faces(nodes, edges)
    courses = build_courses(per_edge, edges, nodes, theta, scale,
                            a.bearing_tol, a.dist_tol, hints=ew_hints(per_seg))
    rings, faces_full = close_faces(faces, edges, nodes, courses)
    link_reports = validate_links(links, edges, nodes, courses, theta)
    # Emit plan lines in north-up world units (matching plat2json.py, plan2dxf.py,
    # LS_IMPORTPLAN, and civil3d-mcp) and align course["px"] to the same frame.
    elines = to_world_lines(nodes, edges, scale=scale,
                            page_height_pt=key.get("page_height_pt"))
    for c in courses:
        ei = c["seg"]
        if 0 <= ei < len(elines):
            c["px"] = list(elines[ei][:4])

    flagged = [c for c in courses if c["flags"]]
    clean = [c for c in courses if not c["flags"]]
    bad_rings = [r for r in rings
                 if r["misclosure"] > 0.02 * math.sqrt(max(r["legs"], 1))
                 and (r["misclosure"] / max(r["perimeter"], 1e-9)) > 1e-4]
    bad_links = [r for r in link_reports
                 if r["status"] == "evaluated" and r["beyond_tolerance"]]

    reasons = needs_human_reasons(
        len(courses), len(flagged), len(faces), faces_full, len(bad_rings),
        len(bad_links), n_in, n_b)

    plan = {
        "schema": "plan2/assoc-v1",
        "unit": a.unit,
        "coords": "world-north-up" if scale else "page-north-up",
        "source": {"key": os.path.basename(a.key),
                   "reads": os.path.basename(a.reads),
                   "pdf": key.get("pdf"), "page": key.get("page")},
        "rotation_deg": round(theta, 4),
        "rotation_inliers": f"{n_in}/{n_b}",
        "scale_unit_per_pt": round(scale, 6) if scale else None,
        "scale_samples": n_s,
        "courses": courses,
        "rings": rings,
        "links": link_reports,
        # lines = the PLANARIZED edges (same ink as the chains, split at X/T
        # junctions) as [x1, y1, x2, y2, layer] in north-up world units — the
        # layer string is REQUIRED by LS_IMPORTPLAN's schema; course.seg and
        # ring.segs index into this list, so every consumer keeps working.
        "lines": elines,
        "arcs": [],
        "circles": [],
        "texts": [],
        "report": {
            "segments": len(segs),
            "edges": len(edges),
            "faces": len(faces),
            "faces_fully_coursed": faces_full,
            "courses": len(courses),
            "courses_clean": len(clean),
            "courses_flagged": len(flagged),
            "rings_closed": len(rings),
            "rings_beyond_tolerance": len(bad_rings),
            "links_evaluated": sum(r["status"] == "evaluated" for r in link_reports),
            "links_not_evaluable": sum(r["status"] == "not_evaluable" for r in link_reports),
            "links_beyond_tolerance": len(bad_links),
            "flagged_course_fraction": round(len(flagged) / len(courses), 3)
                                       if courses else None,
            "needs_human_reasons": reasons,
            "needs_human": bool(reasons),
        },
    }
    out = a.out or a.reads.replace("_assoc_reads", "_plan_assoc")\
                          .replace(".assoc.json", ".plan_assoc.json")
    json.dump(plan, open(out, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    r = plan["report"]
    print(f"[{os.path.basename(out)}] theta={theta:.3f}deg "
          f"(inliers {n_in}/{n_b}), scale={scale and round(scale,4)} "
          f"{a.unit}/pt ({n_s} samples)")
    print(f"  {r['segments']} chains -> {r['edges']} edges, {r['faces']} faces "
          f"({r['faces_fully_coursed']} fully coursed)")
    print(f"  courses: {r['courses']} ({r['courses_clean']} clean, "
          f"{r['courses_flagged']} flagged); rings closed: {r['rings_closed']}"
          f" ({r['rings_beyond_tolerance']} beyond tolerance)")
    for ring in rings:
        print(f"    ring {ring['legs']} legs, perimeter {ring['perimeter']} "
              f"{a.unit}, misclosure {ring['misclosure']} -> {ring['precision']}")
    for link in link_reports:
        if link["status"] == "evaluated":
            print(f"    link {link['id']} {link['legs']} legs, length {link['length']} "
                  f"{a.unit}, misclosure {link['misclosure']} -> {link['precision']}")
        else:
            print(f"    link {link['id']}: not evaluable ({link['reason']})")
    print(f"  needs_human: {r['needs_human']}"
          + (f"  ({', '.join(r['needs_human_reasons'])})" if r["needs_human_reasons"] else ""))


if __name__ == "__main__":
    main()
