#!/usr/bin/env python3
"""plat2json — extract drawable geometry from a vector survey-plat PDF.

Reads a vector PDF plat (LTSA-style: linework flattened to line segments, text
as stroked glyphs, no text layer, no arc primitives), isolates the parcel
linework, vectorizes it, and writes a plan-JSON of world-coordinate geometry
that Open CAD Studio's LandSurvey plugin (LS_IMPORTPLAN) — or any consumer —
can draw. One extraction, many sinks.

STATUS: experimental. Output is a rough geometry skeleton, NOT survey-grade:
  * geometry comes out as many short Hough segments (fragment-soup, ~100+
    segments for ~10 real edges) — needs skeleton path-tracing to clean up;
  * arcs are NOT fitted here (see fit_arcs.py / arc_refine.py);
  * labels (bearings, distances, curve r=/a=) are NOT read HERE — label reading
    is solved separately by the VLM reader (per-sheet median bearing recall 0.95
    on the 100-sheet NCDOT corpus — see eval/results/RESULTS.md); the open work
    is label→segment association, i.e. joining that reader's values to this
    script's geometry.

Pipeline: render -> binarize (Otsu) -> keep long connected components as
linework (drop the page border) -> largest = the parcel -> skeletonize ->
HoughLinesP -> map paper-points to ground metres at the plot scale, Y flipped
north-up.

Usage:
    python plat2json.py INPUT.pdf OUTPUT.json [--dpi 300] [--plot-scale 250]
"""
import argparse
import json
import math
import sys


def _cross2(a, b):
    """Scalar cross product for 2D vectors (np.cross(2D) is deprecated)."""
    return float(a[0] * b[1] - a[1] * b[0])


def merge_collinear(chains, ang_tol_deg=28.0, max_gap=5.0, tail=8):
    """Good-continuation merge: re-join raw skeleton chains across junctions.

    Every tick mark, crossing, or label touch splits a real drawn line into
    junction-to-junction fragments; judging min_len against the FRAGMENTS is
    what silently discarded most of the lot fabric (measured by
    overlay_check.py: 34.5% -> ~70% linework coverage on 482.pdf when the cut
    no longer sees fragments). At each junction, pair chain ends that continue
    each other (endpoints within max_gap px, outward directions within
    ang_tol of anti-parallel), greedily by best angle; union the pairings into
    merged point runs. Ticks leave a junction at a steep angle and never pair;
    glyph debris has no long continuation, so length (applied AFTER merging)
    stays the discriminator the NOTE below argues for."""
    import numpy as np
    ends = []  # (chain_idx, end, point(r,c), outward unit dir)
    for ci, ch in enumerate(chains):
        if len(ch) < 2:
            continue
        a = np.asarray(ch, dtype=float)
        for end, (p, q) in enumerate(((a[0], a[min(tail, len(a)-1)]),
                                      (a[-1], a[max(-1-tail, -len(a))]))):
            d = p - q
            n = np.hypot(*d)
            if n > 0:
                ends.append((ci, end, p, d / n))
    # candidate pairs from a coarse grid (junction ends sit within a few px)
    cell = max(int(max_gap), 1)
    grid = {}
    for k, (_, _, p, _) in enumerate(ends):
        grid.setdefault((int(p[0]) // cell, int(p[1]) // cell), []).append(k)
    cos_tol = np.cos(np.radians(ang_tol_deg))
    cands = []
    for (gr, gc), ks in grid.items():
        near = [k for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                for k in grid.get((gr + dr, gc + dc), [])]
        for k in ks:
            ci, e, p, d = ends[k]
            for j in near:
                if j <= k or ends[j][0] == ci:
                    continue
                cj, ej, pj, dj = ends[j]
                if np.hypot(*(p - pj)) > max_gap:
                    continue
                c = float(-(d @ dj))          # continuation: outward dirs anti-parallel
                if c >= cos_tol:
                    cands.append((c, k, j))
    links, taken = {}, set()
    for _, k, j in sorted(cands, reverse=True):  # best continuation first
        if k in taken or j in taken:
            continue
        taken.update((k, j))
        a, b = (ends[k][0], ends[k][1]), (ends[j][0], ends[j][1])
        links[a], links[b] = b, a
    merged, seen = [], set()

    def run(ci, enter):
        seq, cur, ent = [], ci, enter
        while cur not in seen:
            seen.add(cur)
            p = list(chains[cur]) if ent == 0 else list(chains[cur])[::-1]
            seq.extend(p if not seq else p[1:] if seq[-1] == p[0] else p)
            nxt = links.get((cur, 1 - ent))
            if not nxt:
                break
            cur, ent = nxt
        return seq

    for ci in range(len(chains)):
        if ci in seen:
            continue
        if (ci, 0) not in links:
            merged.append(run(ci, 0))
        elif (ci, 1) not in links:
            merged.append(run(ci, 1))
    for ci in range(len(chains)):                # closed cycles of linked chains
        if ci not in seen:
            merged.append(run(ci, 0))
    return merged


def repair_topology(polys, max_gap=60.0, ang_tol_deg=25.0, tail_len=25.0,
                    ink=None, long_max=0.0, min_anchor=100.0, absorb=True):
    """Close the breaks that block face formation. Label text printed on a
    line, scan dropouts, and corner monument symbols leave dangling ends —
    planarize+extract_faces formed ~0 lot faces at ANY snap tolerance until
    these were repaired (measured on 482.pdf via a dangling-ends map). Three
    join types, in priority order:

      A) collinear BRIDGE — two ends continue each other through a gap
         (label/dropout break): anti-parallel within ang_tol, mutually on each
         other's direction line (lateral tolerance grows with the gap — end
         directions are least-squares fits, still noisy).
      B) CORNER join — two ends' direction lines intersect ahead of both
         within ~max_gap (the shared vertex sat inside a dropped monument
         symbol): connect through the intersection.
      C) T-EXTEND — a free end whose forward ray meets another polyline
         within ~max_gap: extend to just past the hit so planarize splits.

    max_gap must stay well under the narrowest road width on the sheet, or
    radial lot lines bridge straight across the right-of-way (60 ft =
    ~180 px at 300 dpi / 1\"=100 ft).

    LONG bridges (`long_max` > max_gap, needs `ink`): a boundary line broken
    by an INLINE label ("N 00°06'51\"W — 1258.98'" written in a gap of the
    line itself) can gap several hundred px — beyond any safe blind range.
    The discriminator is the corridor: an inline-label gap contains NO
    linework ink (the label glyphs were dropped by the component filter),
    while a false bridge across a road always crosses curb/centerline ink.
    So beyond max_gap, a bridge must pass a strict collinearity gate AND an
    ink-free-corridor test against `ink` (the linework mask in the same
    pixel space as the polylines).

    `min_anchor`: corner joins (B) and T-extends (C) only fire from chains at
    least this long — ticks and small arc fragments must not manufacture
    corners. Collinear bridges (A) accept shorter chains: the middle pieces
    of a twice-broken boundary line are themselves short, and A's mutual-
    collinearity gate is what protects it.

    Operates on simplified (x, y) vertex arrays; returns the repaired list."""
    import numpy as np
    polys = [np.asarray(p, dtype=np.float64) for p in polys]

    def end_dir(a, end):
        """Outward unit direction at an end, least-squares over the trailing
        tail_len of arc length (robust to skeleton hooks at break points)."""
        pts = a if end == 1 else a[::-1]        # make the end the LAST point
        acc, i = 0.0, len(pts) - 1
        while i > 0 and acc < tail_len:
            acc += float(np.hypot(*(pts[i] - pts[i-1])))
            i -= 1
        seg = pts[i:]
        if len(seg) < 2:
            return None
        c = seg - seg.mean(0)
        d = np.linalg.svd(c, full_matrices=False)[2][0]
        if float(d @ (seg[-1] - seg[0])) < 0:
            d = -d
        return d

    ends = []                                    # (poly, end, point, dir)
    for ci, a in enumerate(polys):
        if len(a) < 2 or np.allclose(a[0], a[-1]):
            continue                              # degenerate, or a closed ring
        if float(np.hypot(*np.diff(a, axis=0).T).sum()) < 6.0:
            continue                              # sub-6 px specks: pure noise

        for end in (0, 1):
            d = end_dir(a, end)
            if d is not None:
                ends.append((ci, end, a[0] if end == 0 else a[-1], d))

    plen_of = [float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
               for a in polys]
    cos_tol = np.cos(np.radians(ang_tol_deg))
    cos_long = np.cos(np.radians(14.0))          # long bridges: strict heading, but
                                                 # loose enough for a curb ARC gap
                                                 # (~10 deg drift over a label break
                                                 # at R~23 units); the ink-free
                                                 # corridor is the real guard
    links, taken = {}, set()                     # (ci,end) -> ((cj,endj), X|None)

    def claim(k, j, X):
        taken.update((k, j))
        a = (ends[k][0], ends[k][1])
        b = (ends[j][0], ends[j][1])
        links[a], links[b] = (b, X), (a, X)

    def corridor_free(p, q):
        """No linework ink strictly between p and q (6 px end margins)."""
        v = q - p
        L = float(np.hypot(*v))
        if L <= 12.0:
            return True
        u = v / L
        H, W = ink.shape
        for t in np.arange(6.0, L - 6.0, 2.0):
            x, y = p + t * u
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < H and 0 <= xi < W and ink[max(0, yi-1):yi+2, max(0, xi-1):xi+2].any():
                return False
        return True

    # ---- A: collinear bridges (shortest first) ----
    hard_max = max(max_gap, long_max if (long_max and ink is not None) else 0.0)
    cands = []
    for k in range(len(ends)):
        ci, e, p, d = ends[k]
        for j in range(k + 1, len(ends)):
            cj, ej, pj, dj = ends[j]
            if cj == ci:
                continue
            v = pj - p
            gap = float(np.hypot(*v))
            if gap > hard_max:
                continue
            # SHORT chains (< 30 px) may only be ABSORBED, not chain freely:
            # a real fragment of a twice-broken line sits between two long
            # pieces and is strictly collinear with them; easement DASHES are
            # short on BOTH sides (dash-to-dash rejected here, or the dashed
            # layer completes itself and subdivides every lot face — measured:
            # a 5000-bridge storm that cost two validated lots), and glyph
            # debris fails collinearity.
            if plen_of[ci] < 30.0 or plen_of[cj] < 30.0:
                if not absorb:
                    continue
                if min(plen_of[ci], plen_of[cj]) < 30.0 and \
                   max(plen_of[ci], plen_of[cj]) < min_anchor:
                    continue
                if float(-(d @ dj)) < cos_long:
                    continue
                if abs(_cross2(d, v)) > 4.0 or abs(_cross2(dj, v)) > 4.0:
                    continue
                if float(d @ v) > 0:
                    cands.append((gap, k, j, None))
                continue
            proj = float(d @ v)
            if proj < 0:
                # OVERLAP WELD: two traces of the same line passing each other
                # (ends point apart). planarize cannot join collinear overlaps
                # (the parallel line-line solve is degenerate), so weld here:
                # anti-parallel, laterally tight, backtrack <= 25 px, joined
                # through the midpoint so node clustering absorbs the fold.
                if proj < -25.0 or float(-(d @ dj)) < cos_tol:
                    continue
                if abs(_cross2(d, v)) > 6.0 or abs(_cross2(dj, v)) > 6.0:
                    continue
                cands.append((abs(proj), k, j, (p + pj) / 2.0))
                continue
            if gap < 1e-9:
                continue
            if gap <= max_gap:
                if float(-(d @ dj)) < cos_tol:
                    continue
                # 6 px lateral floor: DP eps + skeleton jitter + dash offset
                # stack to ~5 px; parallel easement dashes sit far beyond it
                lat = max(6.0, 0.20 * gap)
                if abs(_cross2(d, v)) > lat or abs(_cross2(dj, v)) > lat:
                    continue                      # not mutually collinear
            else:                                 # long bridge: strict + empty corridor
                if float(-(d @ dj)) < cos_long:
                    continue
                if abs(_cross2(d, v)) > 6.0 or abs(_cross2(dj, v)) > 6.0:
                    continue
                if not corridor_free(p, pj):
                    continue
            cands.append((gap, k, j, None))
    nA = nL = 0
    for gap, k, j, X in sorted(cands, key=lambda t: t[0]):
        if k not in taken and j not in taken:
            claim(k, j, X)
            if gap > max_gap:
                nL += 1
            else:
                nA += 1

    # ---- B: corner joins through the direction-line intersection ----
    cands = []
    for k in range(len(ends)):
        if k in taken or plen_of[ends[k][0]] < min_anchor:
            continue
        ci, e, p, d = ends[k]
        for j in range(k + 1, len(ends)):
            if j in taken or ends[j][0] == ci or plen_of[ends[j][0]] < min_anchor:
                continue
            cj, ej, pj, dj = ends[j]
            den = _cross2(d, dj)
            if abs(den) < 0.17:                  # near-parallel: A's business
                continue
            v = pj - p
            ti = _cross2(v, dj) / den    # p + ti*d = intersection
            tj = _cross2(v, d) / den     # pj + tj*dj = same point
            if 0.0 <= ti <= max_gap and 0.0 <= tj <= max_gap and ti + tj > 1.0:
                cands.append((ti + tj, k, j, p + ti * d))
    nB = 0
    for _, k, j, X in sorted(cands, key=lambda t: t[0]):
        if k not in taken and j not in taken:
            claim(k, j, X)
            nB += 1

    # ---- B2: junction reconstruction — several free ends clustered around
    # an EATEN crossing (a corner/monument dot at an X junction leaves 3-4
    # line ends around a hole; pairwise corner joins cannot rebuild a 4-way).
    # Weld every free anchor-length end in the cluster to the common point;
    # planarize's node clustering then makes it one junction. ----
    nB2 = 0
    free = [k for k in range(len(ends))
            if k not in taken and plen_of[ends[k][0]] >= min_anchor]
    for k in free:
        if k in taken:
            continue
        grp = [j for j in free if j not in taken
               and float(np.hypot(*(ends[j][2] - ends[k][2]))) <= 30.0]
        if len(grp) < 2:
            continue
        X = np.mean([ends[j][2] for j in grp], axis=0)
        # every member's outward ray must POINT AT the weld point (ahead,
        # within ~35 deg) — otherwise two unrelated stubs that merely pass
        # near each other get fused into a chord that cuts a real face
        # (measured: -1 validated lot with unconditional centroid welding)
        ok = []
        for j in grp:
            w = X - ends[j][2]
            L = float(np.hypot(*w))
            if L < 3.0 or float(ends[j][3] @ (w / L)) >= 0.82:
                ok.append(j)
        if len(ok) < 3:
            continue          # 2-end joins are phase A/B's business — a pair
                              # weld here just fuses stubs that happen to pass
                              # near each other; B2 exists for eaten MULTI-way
                              # junctions only
        for j in ok:
            cj, ej = ends[j][0], ends[j][1]
            if ej == 0:
                polys[cj] = np.vstack([X[None, :], polys[cj]])
            else:
                polys[cj] = np.vstack([polys[cj], X[None, :]])
            taken.add(j)
        nB2 += 1

    # ---- C: T-extend remaining free ends onto crossing linework ----
    nC = 0
    dense, owner = [], []
    for ci, a in enumerate(polys):
        for s in range(len(a) - 1):
            L = float(np.hypot(*(a[s+1] - a[s])))
            n = max(2, int(L / 2.0) + 1)
            t = np.linspace(0, 1, n)[:, None]
            dense.append(a[s] + t * (a[s+1] - a[s]))
            owner.extend([ci] * n)
    dense = np.vstack(dense); owner = np.asarray(owner)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(dense)
    except ImportError:
        tree = None
    if tree is not None:
        for k, (ci, e, p, d) in enumerate(ends):
            if k in taken or plen_of[ci] < min_anchor:
                continue
            for t in np.arange(3.0, max_gap, 2.0):
                q = p + t * d
                dd, jj = tree.query(q, k=8)
                hit = [x for x, di in zip(np.atleast_1d(jj), np.atleast_1d(dd))
                       if di <= 2.5 and owner[x] != ci]
                if hit:
                    ext = p + (t + 3.0) * d      # overshoot so planarize splits
                    if e == 0:
                        polys[ci] = np.vstack([ext[None, :], polys[ci]])
                    else:
                        polys[ci] = np.vstack([polys[ci], ext[None, :]])
                    nC += 1
                    break
    print(f"  [repair] joins: {nA} bridge + {nL} long-bridge + {nB} corner "
          f"+ {nB2} junction + {nC} T-extend", file=sys.stderr)

    # ---- assemble A/B links into merged polylines ----
    merged, seen = [], set()

    def run(ci, enter):
        seq, cur, ent = [], ci, enter
        while cur not in seen:
            seen.add(cur)
            a = polys[cur] if ent == 0 else polys[cur][::-1]
            seq.append(a)
            nxt = links.get((cur, 1 - ent))
            if not nxt:
                break
            (cur, ent), X = nxt
            if X is not None:
                seq.append(np.asarray(X, dtype=np.float64)[None, :])
        return np.vstack(seq)

    for ci in range(len(polys)):
        if ci in seen:
            continue
        if (ci, 0) not in links:
            merged.append(run(ci, 0))
        elif (ci, 1) not in links:
            merged.append(run(ci, 1))
    for ci in range(len(polys)):
        if ci not in seen:
            merged.append(run(ci, 0))
    return merged


def _periodic_member_pattern(lengths):
    """Return a dash-dot pattern score, or None when support is not bimodal.

    The exact phase is irrelevant. Missing members are tolerated, but the
    projected ink lengths must form distinct long/short classes and may not
    contain runs of three same-class members.
    """
    import numpy as np
    values = np.asarray(lengths, float)
    if len(values) < 5:
        return None
    short, long = float(np.percentile(values, 25)), float(np.percentile(values, 75))
    if short <= 0 or long / short < 2.0:
        return None
    threshold = math.sqrt(short * long)
    classes = values >= threshold
    if classes.sum() < 2 or (~classes).sum() < 2:
        return None
    if any(classes[i] == classes[i + 1] == classes[i + 2]
           for i in range(len(classes) - 2)):
        return None
    transitions = sum(classes[i] != classes[i + 1] for i in range(len(classes) - 1))
    return transitions / (len(classes) - 1)


def _period_two_score(values):
    """Score an alternating sequence by lag-2 repeatability.

    Dash-dot drawings often rasterize the dot as a short dash, making ink
    lengths unreliable while successive blank or centroid gaps still alternate.
    """
    import numpy as np
    values = np.asarray(values, float)
    if len(values) < 4 or np.any(values < 0):
        return None
    scale = max(float(np.ptp(values)), 0.1 * float(values.mean()), 1e-9)
    lag_one = float(np.median(np.abs(np.diff(values)))) / scale
    lag_two = float(np.median(np.abs(values[2:] - values[:-2]))) / scale
    even, odd = values[::2], values[1::2]
    phase_delta = abs(float(even.mean() - odd.mean())) / max(float(values.mean()), 1e-9)
    if phase_delta < 0.2 or lag_one < 1.5 * max(lag_two, 0.05):
        return None
    return max(0.0, 1.0 - lag_two)


def _period_three_score(values):
    """Score a dash-DOUBLE-dot (chain/phantom) sequence by lag-3 repeatability.

    The ISO chain line is long·short·short repeating (period 3). Rasterized
    dots are short dashes, so ink lengths carry the signal: a long dash every
    third member, with two short dots between. Lag-3 repeatability is the
    discriminator (lag-2 would flag the long-short and short-short pairs as
    noisy); the 1:2 long:short count ratio per period is the corroboration.
    """
    import numpy as np
    values = np.asarray(values, float)
    if len(values) < 6 or np.any(values < 0):
        return None
    scale = max(float(np.ptp(values)), 0.1 * float(values.mean()), 1e-9)
    lag_three = float(np.median(np.abs(values[3:] - values[:-3]))) / scale
    # bimodal check: long dashes vs dots, with ~2x dots per long
    med = float(np.median(values))
    longs = values[values > med * 1.5]
    shorts = values[values <= med * 1.5]
    if len(longs) < 2 or len(shorts) < 3:
        return None
    ratio = len(shorts) / max(len(longs), 1)
    if not (1.5 <= ratio <= 3.0):
        return None
    if lag_three > 0.35:
        return None
    return max(0.0, 1.0 - lag_three)


def dash_trains(bw, line_px, polys, min_members=5, gap_px=90.0, lat_px=6.0,
                 shadow_px=70.0, periodic=False):
    """Reconstruct DASHED lines the component filter necessarily drops.

    The 482 Yellowstone frontage is a uniform ~34 px long-dash line: every
    dash is under the line_px component threshold, so the entire subdivision
    boundary along the road never reaches the skeleton (measured: 82% of the
    region's ink deleted, 2 of 18 parcels unclosable). Size cannot separate
    boundary dashes (34 px) from easement dashes (17-33) or text glyphs
    (14-31); shape and context can:
      * members must be ELONGATED (aspect >= 3) and axis-aligned with the
        train — text glyphs are blobby with random axes;
      * a train is >= min_members collinear members with small lateral
        deviation — spurious chains die immediately;
      * EASEMENT trains are parallel SHADOWS of a traced parent line at
        10-20 ft offset: any train with >50% of its length within shadow_px
        of a parallel traced polyline is dropped. A standalone boundary
        train has no parent and survives.
    Returns extra polylines [(x0,y0),(x1,y1)] in the same pixel frame."""
    import numpy as np
    import cv2
    baseline = dash_trains(bw, line_px, polys, min_members, gap_px, lat_px,
                           shadow_px, periodic=False) if periodic else []
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    dashes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        md = max(w, h)
        min_component = 3 if periodic else 8
        if not (min_component <= md < line_px) or area < (3 if periodic else 6):
            continue
        ys, xs = np.nonzero(lab[y:y+h, x:x+w] == i)
        pts = np.column_stack([xs + x, ys + y]).astype(float)
        c = pts - pts.mean(0)
        cov = (c.T @ c) / max(len(c) - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        # elongation floor is LOW (1.7): a heavy boundary line's dashes are
        # thick (40x20 px, elong ~2) — same range as some glyphs, so the
        # glyph rejection burden moves to the TRAIN gates (member-axis
        # agreement + straightness + uniform spacing below)
        elong = (evals[1] / max(evals[0], 1e-9)) ** 0.5 if evals[1] > 0 else 0.0
        is_dot = periodic and md <= max(9, 0.15 * line_px) and elong < 1.7
        if elong < 1.7 and not is_dot:
            continue                              # blobby: glyph, not a dash
        dashes.append((pts.mean(0), evecs[:, 1] / np.hypot(*evecs[:, 1]),
                        md, elong, pts, is_dot))
    if not dashes:
        return baseline
    C = np.array([d[0] for d in dashes])
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(C)
    except ImportError as error:
        raise RuntimeError("dash reconstruction requires scipy") from error

    used = set()
    trains = []          # list of (polyline_pts, direction) — polyline is Nx2 array
    for s in range(len(dashes)):
        if s in used:
            continue
        if dashes[s][5]:
            continue                              # dots support a dash-seeded line only
        # Walk in both directions from the seed, tracking halves separately
        # so the members come out in walk order (needed for curve fitting).
        forward, backward = [], []
        for direction in (+1.0, -1.0):
            head = dashes[s][1] * direction
            cur = dashes[s][0]
            half = forward if direction > 0 else backward
            while True:
                cand = None
                for j in tree.query_ball_point(cur, gap_px):
                    if j in used or j == s or j in forward or j in backward:
                        continue
                    v = C[j] - cur
                    dist = float(np.hypot(*v))
                    if dist < 1e-9 or float(v @ head) < 0.7 * dist:
                        continue                  # not ahead along the train
                    if abs(float(head[0] * v[1] - head[1] * v[0])) > lat_px:
                        continue                  # off the line
                    # a thick dash (low elongation) has an unstable PCA axis
                    # — only trust the axis test on clearly elongated members
                    if not dashes[j][5] and dashes[j][3] >= 3.0 \
                            and abs(float(dashes[j][1] @ head)) < 0.90:
                        continue                  # member axis disagrees
                    if cand is None or dist < cand[0]:
                        cand = (dist, j)
                if cand is None:
                    break
                _, j = cand
                half.append(j)
                head = (C[j] - cur) / max(float(np.hypot(*(C[j] - cur))), 1e-9)
                cur = C[j]
        members = list(reversed(backward)) + [s] + forward
        if len(members) < min_members:
            continue
        P = C[members]
        # RANSAC-trim to the best straight subset: a greedy chain can hop
        # between two PARALLEL dash lines (boundary + road edge ~60-90 px
        # apart) mid-run — the true line's inliers survive, the hop doesn't
        best = None
        for ai in range(min(len(P), 20)):
            for bi in range(ai + 1, min(len(P), 20)):
                dd = P[bi] - P[ai]
                L = float(np.hypot(*dd))
                if L < 50.0:
                    continue
                dd = dd / L
                offsets = P - P[ai]
                r = np.abs(dd[0] * offsets[:, 1] - dd[1] * offsets[:, 0])
                inl = r <= lat_px
                if best is None or int(inl.sum()) > best[0]:
                    best = (int(inl.sum()), dd, ai, inl)

        if best is not None and best[0] >= min_members:
            # ---- STRAIGHT train (existing behavior, unchanged) ----
            _, d, ai, inl = best
            # If a significant fraction of members are straight-fit OUTLIERS,
            # the train may be a CURVE the RANSAC partially fit as straight.
            # Try the curve path on ALL members; if it passes, prefer it
            # (it explains more members and preserves the curved geometry).
            n_outliers = len(members) - best[0]
            if n_outliers > 0.3 * len(members) and len(members) >= min_members:
                pass  # fall through to the curve path below
            else:
                P = P[inl]
                kept_members = [m for m, k in zip(members, inl) if k]
                center = P.mean(0)
                t = (P - center) @ d
                order = np.argsort(t)
                projected = []
                for member in kept_members:
                    ink_t = (dashes[member][4] - center) @ d
                    projected.append((float(ink_t.min()), float(ink_t.max())))
                projected = [projected[index] for index in order]
                lengths = [end - start for start, end in projected]
                blank_gaps = [max(0.0, projected[i + 1][0] - projected[i][1])
                              for i in range(len(projected) - 1)]
                span = float(t.max() - t.min())
                min_span = 3.0 * line_px if periodic else 300.0
                if span < min_span:
                    continue                              # too short to be a drawn line
                if periodic:
                    pattern_score = _periodic_member_pattern(lengths)
                    gap_score = _period_two_score(blank_gaps)
                    chain_score = _period_three_score(lengths)
                    if max(pattern_score or 0.0, gap_score or 0.0,
                           chain_score or 0.0) < 0.75:
                        continue
                    if blank_gaps and np.percentile(blank_gaps, 90) > gap_px:
                        continue
                else:
                    center_gaps = np.diff(np.sort(t))
                    if len(center_gaps) >= 4 and float(
                            center_gaps.std() / max(center_gaps.mean(), 1e-9)) > 0.45:
                        continue                          # irregular spacing: text, not dashes
                a = center + d * projected[0][0]
                b = center + d * projected[-1][1]
                used.update(kept_members)
                trains.append((np.array([a, b]), d))
                continue

        # ---- CURVED train fallback (new) ----
        # The straight RANSAC rejected this chain — too few collinear inliers.
        # If the members form a GENTLE CURVE (turn angles < 35 deg between
        # consecutive segments), accept it as a curved dash train. This is
        # what unblocks the chain-line PERIMETER of proposal drawings
        # (R=20/27/40 street returns) that the straight-only fit drops.
        P_curve = C[members]
        if len(P_curve) < min_members:
            continue
        # gentle-turn check: no consecutive triple turns more than 35 deg
        max_turn = 0.0
        for i in range(1, len(P_curve) - 1):
            v1 = P_curve[i] - P_curve[i - 1]
            v2 = P_curve[i + 1] - P_curve[i]
            n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            cos_t = float(v1 @ v2) / (n1 * n2)
            cos_t = max(-1.0, min(1.0, cos_t))
            max_turn = max(max_turn, math.degrees(math.acos(cos_t)))
        if max_turn > 35.0:
            continue                  # too kinky: not a smooth curve
        # arc-length projection for the pattern check
        seg_lens = np.array([float(np.hypot(*(P_curve[i+1] - P_curve[i])))
                             for i in range(len(P_curve) - 1)])
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_arc = float(cum[-1])
        min_span = 3.0 * line_px if periodic else 300.0
        if total_arc < min_span:
            continue
        # project each member's ink onto its local tangent
        projected = []
        for idx, m in enumerate(members):
            ink = dashes[m][4]
            # local tangent = segment direction at this member's position
            if idx < len(P_curve) - 1:
                tang = P_curve[idx + 1] - P_curve[idx]
            else:
                tang = P_curve[idx] - P_curve[idx - 1]
            tn = float(np.hypot(*tang))
            if tn < 1e-9:
                continue
            tang = tang / tn
            ink_t = ink @ tang - ink @ tang  # placeholder
            # project ink onto tangent, centered at the member centroid
            cen = dashes[m][0]
            rel = (ink - cen) @ tang
            arc_pos = cum[idx]
            projected.append((float(arc_pos + rel.min()),
                              float(arc_pos + rel.max())))
        projected.sort()
        lengths = [end - start for start, end in projected]
        blank_gaps = [max(0.0, projected[i + 1][0] - projected[i][1])
                      for i in range(len(projected) - 1)]
        if periodic:
            pattern_score = _periodic_member_pattern(lengths)
            gap_score = _period_two_score(blank_gaps)
            chain_score = _period_three_score(lengths)
            if max(pattern_score or 0.0, gap_score or 0.0,
                   chain_score or 0.0) < 0.75:
                continue
            if blank_gaps and np.percentile(blank_gaps, 90) > gap_px:
                continue
        else:
            center_gaps = np.diff([p[0] for p in projected])
            if len(center_gaps) >= 4 and float(
                    center_gaps.std() / max(center_gaps.mean(), 1e-9)) > 0.45:
                continue                          # irregular spacing
        # Douglas-Peucker simplify the curve to its vertices
        approx = cv2.approxPolyDP(
            P_curve.astype(np.int32).reshape(-1, 1, 2),
            lat_px, False).reshape(-1, 2).astype(float)
        if len(approx) < 2:
            continue
        used.update(members)
        # tangent at the midpoint for shadow-filter parallelism check
        mid = len(approx) // 2
        if len(approx) > mid + 1:
            d = approx[mid + 1] - approx[mid]
        elif len(approx) > 1:
            d = approx[-1] - approx[0]
        else:
            continue
        dn = float(np.hypot(*d))
        if dn < 1e-9:
            continue
        d = d / dn
        trains.append((approx, d))

    # shadow filter against traced polylines (now handles multi-point trains)
    segs = []
    for p in polys:
        arr = np.asarray(p, float)
        for i in range(len(arr) - 1):
            segs.append((arr[i], arr[i+1]))
    out = []
    n_shadowed = 0
    for pts, d in trains:
        # sample along the polyline (works for 2-point and N-point)
        samples = []
        for i in range(len(pts) - 1):
            for t in np.linspace(0.05, 0.95, max(2, 16 // max(1, len(pts) - 1))):
                samples.append(pts[i] + (pts[i + 1] - pts[i]) * t)
        if not samples:
            continue
        L = float(sum(np.hypot(*(pts[i+1] - pts[i]))
                      for i in range(len(pts) - 1)))
        shadowed = 0
        for q in samples:
            for sa, sb in segs:
                sv = sb - sa
                sl = float(np.hypot(*sv))
                if sl < 20.0 or abs(float((sv / sl) @ d)) < 0.966:
                    continue                      # short or not parallel
                tt = max(0.0, min(1.0, float((q - sa) @ sv) / (sl * sl)))
                if float(np.hypot(*(sa + tt * sv - q))) <= shadow_px:
                    shadowed += 1
                    break
        if shadowed / len(samples) > 0.5:
            n_shadowed += 1
            print(f"  [dash] shadow-dropped: ({pts[0][0]:.0f},{pts[0][1]:.0f})"
                  f" -> ({pts[-1][0]:.0f},{pts[-1][1]:.0f}) len {L:.0f}px",
                  file=sys.stderr)
            continue                              # easement shadow of a real line
        print(f"  [dash] kept: ({pts[0][0]:.0f},{pts[0][1]:.0f})"
              f" -> ({pts[-1][0]:.0f},{pts[-1][1]:.0f}) len {L:.0f}px"
              f" ({len(pts)} pts)", file=sys.stderr)
        out.append([(float(p[0]), float(p[1])) for p in pts])
    if not periodic:
        return out

    # Periodic support is additive: never trade away a proven uniform train.
    # Keep a new hypothesis only when it is not the same collinear span.
    # (For multi-point curved trains, dedup against the first+last segment
    # direction — conservative but safe; curves are rare and the straight
    # dedup is the load-bearing path.)
    merged = list(baseline)
    for candidate in out:
        ca = np.asarray(candidate[0], float)
        cb = np.asarray(candidate[-1], float)
        cd = cb - ca
        clen = float(np.hypot(*cd))
        if clen <= 0:
            continue
        cd /= clen
        duplicate = False
        for index, existing in enumerate(merged):
            ea = np.asarray(existing[0], float)
            eb = np.asarray(existing[-1], float)
            ed = eb - ea
            elen = float(np.hypot(*ed))
            if elen <= 0:
                continue
            ed /= elen
            if abs(float(cd @ ed)) < 0.995:
                continue
            offset = abs(float(cd[0] * (ea - ca)[1] - cd[1] * (ea - ca)[0]))
            cspan = sorted((float(ca @ cd), float(cb @ cd)))
            espan = sorted((float(ea @ cd), float(eb @ cd)))
            overlap = max(0.0, min(cspan[1], espan[1]) - max(cspan[0], espan[0]))
            if offset <= lat_px and overlap >= 0.5 * min(clen, elen):
                duplicate = True
                if clen > elen:
                    merged[index] = candidate
                break
        if not duplicate:
            merged.append(candidate)
    return merged


def _corridor_frac(a, mask, step=4.0):
    """Fraction of points sampled every `step` px along polyline `a` (Nx2,
    x,y) that land on nonzero mask pixels."""
    import numpy as np
    H, W = mask.shape
    hits = tot = 0
    for i in range(len(a) - 1):
        (px, py), (qx, qy) = a[i], a[i + 1]
        n = max(1, int(math.hypot(qx - px, qy - py) / step))
        for t in range(n + 1):
            x, y = px + (qx - px) * t / n, py + (qy - py) * t / n
            xi, yi = int(round(x)), int(round(y))
            tot += 1
            if 0 <= xi < W and 0 <= yi < H and mask[yi, xi]:
                hits += 1
    return hits / max(1, tot)


def trace_polylines(skel, eps, min_len, merge=True, bridge_px=0.0, ink=None,
                    absorb=True, corridor_mask=None, rescue_floor=0.4,
                    chain_dump=None):
    """Walk a 1-px skeleton into ordered polylines, replacing Hough's fragment-
    soup (one curve -> many short stray segments) with one ordered polyline per
    edge. Split the skeleton graph at endpoints/junctions (degree != 2), trace
    each degree-2 chain between them, then seed any remaining closed loops (a
    boundary ring has no endpoints); re-join collinear chains across junctions
    (merge_collinear) so a real line chopped by ticks/crossings is judged
    whole; drop merged chains shorter than min_len px (spurs, ticks, mesh
    detail, stroked-glyph debris); Douglas-Peucker each survivor down to its
    vertices. Returns a list of polylines, each a list of (x, y) px pts."""
    import numpy as np
    import cv2
    ys, xs = np.where(skel > 0)
    pts = set(zip(ys.tolist(), xs.tolist()))
    N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        r, c = p
        return [q for q in ((r + dr, c + dc) for dr, dc in N8) if q in pts]

    deg = {p: len(nbrs(p)) for p in pts}
    used = set()  # consumed edges, as frozenset({a, b})

    def walk(start, nxt):
        path = [start, nxt]
        used.add(frozenset((start, nxt)))
        prev, cur = start, nxt
        while deg.get(cur, 0) == 2:  # follow the chain until a node or dead end
            ahead = [q for q in nbrs(cur)
                     if q != prev and frozenset((cur, q)) not in used]
            if not ahead:
                break
            q = ahead[0]
            used.add(frozenset((cur, q)))
            path.append(q)
            prev, cur = cur, q
        return path

    chains = []
    for p in pts:                      # branches anchored at endpoints/junctions
        if deg[p] != 2:
            for q in nbrs(p):
                if frozenset((p, q)) not in used:
                    chains.append(walk(p, q))
    for p in pts:                      # leftover closed loops (all degree-2)
        if deg[p] == 2:
            for q in nbrs(p):
                if frozenset((p, q)) not in used:
                    chains.append(walk(p, q))

    def plen(a):  # polyline pixel length
        return float(np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1])).sum()) if len(a) > 1 else 0.0

    # NOTE: a topology-aware "spur prune" (drop only chains that dead-end at a
    # degree-1 pixel) was tried and reverted - busy-sheet noise is a connected
    # MESH of short junction-to-junction segments (hatching, dimension structure,
    # fine detail), not dead-end spurs, so length is the robust discriminator.
    # merge_collinear keeps that stance: length still decides, but only after
    # fragments of the same drawn line are re-joined across junctions.
    if merge:
        chains = merge_collinear(chains)
    # simplify FIRST: repair_topology fits end directions from vertices, and
    # DP vertices are far less noisy than raw skeleton pixels (hooks at breaks)
    simp = []
    for ch in chains:
        a = np.array([[c, r] for r, c in ch], dtype=np.float64)  # (x, y) = (col, row)
        if len(a) >= 3:
            s = cv2.approxPolyDP(a.astype(np.int32).reshape(-1, 1, 2), eps, False)
            a = s.reshape(-1, 2).astype(np.float64)
        simp.append(a)
    if bridge_px > 0:
        # repair breaks AFTER junction merging. EVERY chain participates in
        # phase A — a length cutoff here recreates the unreachable-island bug
        # one level down (a 15 px fragment between two label breaks gets
        # excluded, its neighbors' direct bridge is corridor-blocked by the
        # fragment's own ink, and min_len later deletes it, leaving a hole).
        # Corner/T/junction phases gate on min_anchor internally so ticks and
        # debris can't manufacture structure.
        simp = repair_topology(simp, max_gap=bridge_px, ink=ink,
                               long_max=4.0 * bridge_px,
                               min_anchor=min_len * 0.5, absorb=absorb)
    # NOTE: an "extension rescue" (keep 0.4-1.0x min_len chains that collinearly
    # continue an accepted chain's end) was tried and REVERTED: it re-admitted a
    # chain that cut LOT 8's closed ring (-1 parcel) without closing the lots it
    # targeted. The min_len cut stays hard for un-located chains; the ONLY
    # sub-threshold path is the corridor rescue below, gated on an EXTERNAL
    # positional prior (parcel-fabric corridor via fabric_compare
    # --corridor-out), so debris outside the corridor can never re-enter.
    out, n_resc = [], 0
    for a in simp:
        L = plen(a)
        keep, resc, frac = L >= min_len, False, None
        if corridor_mask is not None and not keep and L >= rescue_floor * min_len:
            frac = _corridor_frac(a, corridor_mask)
            resc = frac >= 0.7
            keep = resc
            if resc:
                n_resc += 1
                print(f"  [rescue] kept {L:.0f}px chain in corridor "
                      f"({frac:.0%} inside) at ({a[0][0]:.0f},{a[0][1]:.0f})->"
                      f"({a[-1][0]:.0f},{a[-1][1]:.0f})", file=sys.stderr)
        if chain_dump is not None:
            if frac is None and corridor_mask is not None:
                frac = _corridor_frac(a, corridor_mask)
            chain_dump.append({"len_px": round(L, 1), "kept": bool(keep),
                               "rescued": resc, "corridor_frac": frac,
                               "pts_px": [[float(x), float(y)] for x, y in a]})
        if keep:
            out.append([(float(x), float(y)) for x, y in a])
    if corridor_mask is not None:
        print(f"  [rescue] {n_resc} sub-min_len chain(s) rescued in corridor",
              file=sys.stderr)
    return out  # spur / tick / mesh-detail / glyph debris dropped


def main():
    ap = argparse.ArgumentParser(description="Vector survey-plat PDF -> plan-JSON geometry.")
    ap.add_argument("pdf", help="input vector plat PDF")
    ap.add_argument("out", help="output plan-JSON path")
    ap.add_argument("--dpi", type=int, default=300, help="render DPI (default 300)")
    ap.add_argument("--plot-scale", type=float, default=250.0,
                    help="plot scale denominator, e.g. 250 for 1:250 (default 250)")
    ap.add_argument("--layer", default="PROPERTY_LINE", help="layer name for output lines")
    ap.add_argument("--page", type=int, default=0, help="page index (default 0)")
    ap.add_argument("--vectorize", choices=["trace", "hough"], default="trace",
                    help="skeleton -> geometry: 'trace' = ordered polylines "
                         "(default, clean); 'hough' = legacy fragment segments")
    ap.add_argument("--simplify-eps", type=float, default=2.0,
                    help="Douglas-Peucker epsilon (px) for --vectorize trace (default 2.0)")
    ap.add_argument("--min-len", type=float, default=0.0,
                    help="drop traced polylines shorter than N px (default 0 = 3x the "
                         "linework threshold; filters spurs/ticks/mesh-detail/glyphs. "
                         "Raise on detail-dense sheets, lower to keep short lot lines)")
    ap.add_argument("--mask-text", action=argparse.BooleanOptionalAction, default=True,
                    help="erase the PDF text layer's word boxes from the raster before "
                         "skeletonizing, so labels don't pollute the linework (default on; "
                         "no-ops on scans / stroked-glyph plats with no text layer)")
    ap.add_argument("--merge-collinear", action=argparse.BooleanOptionalAction, default=True,
                    help="re-join collinear skeleton chains across junctions before the "
                         "min-len cut, so lines chopped by ticks/crossings are judged "
                         "whole instead of discarded as fragments (default on)")
    ap.add_argument("--dash-trains", action=argparse.BooleanOptionalAction, default=True,
                    help="reconstruct DASHED lines (elongated sub-line_px components in "
                         "straight regular trains) that the component filter drops; "
                         "parallel shadows of traced lines (easements) are excluded "
                          "(default on)")
    ap.add_argument("--dash-patterns", choices=["uniform", "periodic"], default="uniform",
                    help="dash reconstruction model: proven uniform spacing, or opt-in "
                         "periodic dash-dot support (default uniform)")
    ap.add_argument("--absorb-fragments", action=argparse.BooleanOptionalAction, default=True,
                    help="let sub-30 px fragments be absorbed into anchor chains during "
                         "repair (strict collinearity; fixes island holes between double "
                         "label breaks). --no-absorb-fragments for ablation.")
    ap.add_argument("--bridge-gaps", type=float, default=0.2,
                    help="bridge collinear dangling ends across label/dropout breaks, "
                         "as a fraction of an inch at the render dpi (default 0.2 = "
                         "60 px at 300 dpi; MUST stay under the narrowest road width "
                         "or radial lot lines bridge across the right-of-way; 0 = off)")
    ap.add_argument("--rescue-corridor", default=None,
                    help="corridor JSON from fabric_compare --corridor-out "
                         "({halfwidth, polylines} in plan units): sub-min_len "
                         "chains lying inside the corridor are kept. The "
                         "corridor GUIDES capture; closure/printed-area gates "
                         "still validate the result.")
    ap.add_argument("--rescue-floor", type=float, default=0.4,
                    help="corridor rescue keeps chains down to this fraction "
                         "of min_len (default 0.4)")
    ap.add_argument("--rescue-erase-corners", action="store_true",
                    help="erase monument-symbol discs at corridor ring "
                         "corners (482-style triangle/dot symbols that weld "
                         "corners into stub-less loops). OFF by default: on "
                         "plats with small shared corner monuments the discs "
                         "break CLOSED neighbours and merge faces (measured "
                         "31->28 lots on the BC Example-plan).")
    ap.add_argument("--dump-chains", default=None,
                    help="write ALL post-repair chains (pre min-len cut, plan "
                         "units, kept/rescued/corridor_frac) to this JSON for "
                         "autopsy")
    ap.add_argument("--roi", default=None,
                    help="drawing ROI as x0,y0,x1,y1 page fractions; overrides "
                         "the largest-CC auto-crop. Use when the drawing is "
                         "several disconnected components (heavy subject "
                         "outline + light context lots) and the auto-crop "
                         "clips to one of them (BCP33476 rezoning sheet)")
    args = ap.parse_args()

    try:
        import fitz  # PyMuPDF
        import cv2
        import numpy as np
        from skimage.morphology import skeletonize
    except ImportError as e:
        sys.exit(f"missing dependency ({e}). Run: pip install -r requirements.txt")

    sc = args.dpi / 72.0
    # 1 paper-point = 1/72 in = 25.4/72 mm; at 1:scale that's *scale ground-mm.
    pt2m = 25.4 / 72 / 1000 * args.plot_scale

    page = fitz.open(args.pdf)[args.page]
    h_pt = page.rect.height
    pix = page.get_pixmap(dpi=args.dpi, colorspace=fitz.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    H, W = g.shape
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Erase the text layer's word boxes so published labels don't pollute the
    # linework skeleton (the big noise source on text-dense vector plats). Exact
    # boxes from the PDF, so no fragile text/line heuristic; no-ops when the page
    # has no text layer (scans, stroked-glyph plats). Small gaps where a label sat
    # on a line are harmless to tracing (the chain just splits and re-traces).
    nmask = 0
    if args.mask_text:
        ox, oy = page.rect.x0, page.rect.y0
        pad = 2
        # get_text("words") coords are in UNROTATED page space; the pixmap is the
        # ROTATED view. On /Rotate pages the untransformed boxes land in the wrong
        # place and erase linework instead of labels (EPP27233's "hatch-shredded"
        # north row was 97 misplaced masks). rotation_matrix is identity at rot 0.
        rot = page.rotation_matrix
        for wx0, wy0, wx1, wy1, *_ in page.get_text("words"):
            r = fitz.Rect(wx0, wy0, wx1, wy1) * rot
            wx0, wy0, wx1, wy1 = r.normalize()
            X0, Y0 = max(0, int((wx0 - ox) * sc) - pad), max(0, int((wy0 - oy) * sc) - pad)
            X1, Y1 = min(W, int((wx1 - ox) * sc) + pad), min(H, int((wy1 - oy) * sc) + pad)
            if X1 > X0 and Y1 > Y0:
                bw[Y0:Y1, X0:X1] = 0
                nmask += 1

    # long connected components = linework; short ones = stroked glyphs (dropped).
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    line_px = int(90 * args.dpi / 400)
    geom = np.zeros_like(bw)
    boxes = []
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if max(w, hh) > line_px and area >= 6:
            if w > 0.9 * W and hh > 0.9 * H:
                continue  # the page border rectangle
            geom[lab == i] = 255
            boxes.append((w * hh, x, y, w, hh))
    if not boxes:
        sys.exit("no linework found — is this a vector plat?")

    if args.roi:
        fx0, fy0, fx1, fy1 = (float(v) for v in args.roi.split(","))
        x0, y0 = int(fx0 * W), int(fy0 * H)
        x1, y1 = int(fx1 * W), int(fy1 * H)
    else:
        boxes.sort(reverse=True)
        _, px, py, pw, ph = boxes[0]  # largest non-border linework CC = the parcel
        m = int(0.04 * max(pw, ph))
        x0, y0 = max(0, px - m), max(0, py - m)
        x1, y1 = min(W, px + pw + m), min(H, py + ph + m)

    cor = None
    if args.rescue_corridor:
        # corridor-driven crop extension: the fabric says the parcels extend
        # here, so the capture window must too. The largest-CC bbox misses
        # boundary legs that are their own CCs (label gaps / monument symbols
        # disconnect them) — on 482.pdf it clipped LOT 1's entire east
        # frontage (solid 265.54' line + corner monument) at the crop edge.
        # Corridor-gated, so the title block / legend can never be pulled in.
        cor = json.load(open(args.rescue_corridor))
        cxs = [(xu / pt2m) * sc for pl in cor["polylines"] for xu, _ in pl]
        cys = [(h_pt - yu / pt2m) * sc for pl in cor["polylines"] for _, yu in pl]
        pad = int(round(cor["halfwidth"] / pt2m * sc)) + 20
        ex0, ey0 = max(0, int(min(cxs)) - pad), max(0, int(min(cys)) - pad)
        ex1, ey1 = min(W, int(max(cxs)) + pad), min(H, int(max(cys)) + pad)
        if ex0 < x0 or ey0 < y0 or ex1 > x1 or ey1 > y1:
            print(f"  [rescue] crop extended ({x0},{y0},{x1},{y1}) -> "
                  f"({min(x0, ex0)},{min(y0, ey0)},{max(x1, ex1)},{max(y1, ey1)})"
                  f" to cover corridor", file=sys.stderr)
            x0, y0 = min(x0, ex0), min(y0, ey0)
            x1, y1 = max(x1, ex1), max(y1, ey1)

        # monument-symbol erasure at corridor ring CORNERS: X/triangle/dot
        # symbols eat the corner vertex, and their outlines trace into
        # stub-less squiggle blobs that no stitch tier can use (LOT 3's north
        # corner: boundary lines end AT a triangle+dot symbol whose outline
        # welds them into a dead loop). Erase a disc at each fabric corner —
        # the two boundary legs become clean stubs, and repair bridges +
        # face_check corner joins rebuild the vertex. Fabric corners are
        # ~2 m grade, so the disc covers halfwidth + symbol size.
        # OPT-IN (--rescue-erase-corners): on plats whose corner monuments
        # are small circles shared with closed neighbours, the discs merge
        # faces instead of freeing stubs.
        r_er = int(round(cor["halfwidth"] / pt2m * sc)) + 22
        n_er = 0
        for pl in cor["polylines"] if args.rescue_erase_corners else []:
            ring = pl[:-1] if pl[0] == pl[-1] else pl
            for i in range(len(ring)):
                ax, ay = ring[i - 1]
                bx, by = ring[i]
                cx2, cy2 = ring[(i + 1) % len(ring)]
                n1 = math.hypot(bx - ax, by - ay)
                n2 = math.hypot(cx2 - bx, cy2 - by)
                if n1 < 1e-9 or n2 < 1e-9:
                    continue
                cosang = ((bx - ax) * (cx2 - bx) + (by - ay) * (cy2 - by)) / (n1 * n2)
                if cosang > math.cos(math.radians(20)):
                    continue          # straight-through vertex, no monument
                fx, fy = (bx / pt2m) * sc, (h_pt - by / pt2m) * sc
                cv2.circle(geom, (int(round(fx)), int(round(fy))), r_er, 0, -1)
                n_er += 1
        if n_er:
            print(f"  [rescue] erased {n_er} corner-monument disc(s) "
                  f"(r={r_er}px) on corridor rings", file=sys.stderr)

    skel = skeletonize(geom[y0:y1, x0:x1] > 0).astype(np.uint8) * 255

    def tf(xpx, ypx):
        xpt, ypt = (xpx + x0) / sc, (ypx + y0) / sc
        return [round(xpt * pt2m, 4), round((h_pt - ypt) * pt2m, 4)]  # metres, north-up

    corridor_mask = None
    if cor is not None:

        def inv_tf(xu, yu):  # plan units -> skeleton-crop px (tf inverted)
            return ((xu / pt2m) * sc - x0, (h_pt - yu / pt2m) * sc - y0)

        corridor_mask = np.zeros(skel.shape, np.uint8)
        th = max(3, int(round(2 * cor["halfwidth"] / pt2m * sc)))
        for pl in cor["polylines"]:
            cpts = np.array([inv_tf(x, y) for x, y in pl], np.int32)
            cv2.polylines(corridor_mask, [cpts], False, 255, th)
        print(f"  [rescue] corridor: {len(cor['polylines'])} ring(s) "
              f"({', '.join(cor.get('lots', []))}), band {th}px wide",
              file=sys.stderr)

    lines, polylines, npoly = [], [], 0
    chain_dump = [] if args.dump_chains else None
    if args.vectorize == "trace":
        polys = trace_polylines(skel, args.simplify_eps, args.min_len or line_px * 3,
                                merge=args.merge_collinear,
                                bridge_px=args.bridge_gaps * args.dpi,
                                ink=geom[y0:y1, x0:x1] > 0,
                                absorb=args.absorb_fragments,
                                corridor_mask=corridor_mask,
                                rescue_floor=args.rescue_floor,
                                chain_dump=chain_dump)
        if chain_dump is not None:
            for c in chain_dump:  # px -> plan units for corridor autopsy
                c["pts_unit"] = [tf(x, y) for x, y in c.pop("pts_px")]
            json.dump({"chains": chain_dump}, open(args.dump_chains, "w"))
            print(f"  [dump] {len(chain_dump)} post-repair chains -> "
                  f"{args.dump_chains}", file=sys.stderr)
        if args.dash_trains:
            trains = dash_trains(bw[y0:y1, x0:x1], line_px, polys,
                                 periodic=args.dash_patterns == "periodic")
            print(f"  [dash] {len(trains)} dashed line(s) reconstructed", file=sys.stderr)
            polys = polys + trains
        npoly = len(polys)
        for poly in polys:
            world = [tf(x, y) for x, y in poly]
            polylines.append([[p[0], p[1]] for p in world] + [args.layer])
            for i in range(len(world) - 1):
                a, b = world[i], world[i + 1]
                if a != b:
                    lines.append([a[0], a[1], b[0], b[1], args.layer])
    else:
        segs = cv2.HoughLinesP(skel, 1, np.pi / 360, threshold=22, minLineLength=14, maxLineGap=6)
        segs = [] if segs is None else segs[:, 0, :]
        for sx0, sy0, sx1, sy1 in segs:
            a, b = tf(sx0, sy0), tf(sx1, sy1)
            lines.append([a[0], a[1], b[0], b[1], args.layer])

    out = {"lines": lines, "arcs": [], "circles": [], "texts": []}
    if polylines:  # ordered chains: clean input for arc-fitting (fit_arcs.py)
        out["polylines"] = polylines
    json.dump(out, open(args.out, "w"))

    if lines:
        xs = [c for L in lines for c in (L[0], L[2])]
        ys = [c for L in lines for c in (L[1], L[3])]
        ext = f"{max(xs) - min(xs):.1f} x {max(ys) - min(ys):.1f} m"
    else:
        ext = "empty"
    how = f"{npoly} ordered polylines" if args.vectorize == "trace" else "hough fragments"
    masked = f", masked {nmask} text boxes" if nmask else ""
    print(f"{len(lines)} segments ({how}{masked}) -> {args.out}  (extent {ext})")
    print("NOTE: geometry only (no arcs/labels). Run fit_arcs.py for arcs; see STATUS.md.")


if __name__ == "__main__":
    main()
