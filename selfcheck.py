#!/usr/bin/env python3
"""Key-free self-check: classify recipe-minus-baseline linework.

Used by compare_recipe.choose_primary to pick baseline vs recipe when the
two traces disagree. No sheet keys, no printed-area keys. Thresholds were
fit on a fixed random half of the NCDOT+Adams dev keys and evaluated on
the other half (see SPLIT_SEED). 482 / epp / frozen sheets are not used
for fitting.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict, deque

# Reproducible 50/50 split of the 80 scored dev sheets (stratified by
# improved/same/regress). Not a per-sheet rule — only used by the
# calibration script and documented in plan.md.
SPLIT_SEED = 20261129

# Snap / connectivity (plan metres). Independent of the 0.50 m coverage
# radius used to *detect* disagreement.
SNAP_M = 1.00
ADDED_TOL_M = 0.50  # a segment is "added" if its midpoint is farther than this

# --- decision thresholds (filled after the train-half sweep; conservative) ---
# Pick recipe only when added ink is mostly attached to the core AND there
# is a closure or label signal, AND other-panel signals are weak.
# Fit on the TRAIN half only (SPLIT_SEED=20261129). Hold-out is used for
# evaluation, not for picking these cuts.
RECIPE_MIN_CONNECTED = 0.70
RECIPE_MAX_ISOLATED = 0.30
# Most added ink on the far side of a MATCHLINE from the baseline
# centroid => neighbouring station / other panel.
BASELINE_MIN_BEYOND_MATCHLINE = 0.50
# Do not auto-publish recipe if a meaningful fraction of added ink has
# already crossed a matchline.
RECIPE_MAX_BEYOND_MATCHLINE = 0.25
# Isolated added component with no core-closure => other panel / decoration.
BASELINE_MIN_ISOLATED = 0.50

PRIMARY_BASELINE = "baseline"
PRIMARY_RECIPE = "recipe"


def _seg_len(s):
    return math.hypot(s[2] - s[0], s[3] - s[1])


def _mid(s):
    return ((s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0)


def _seg_list(geo):
    out = []
    for row in (geo or {}).get("lines") or []:
        if len(row) >= 4:
            out.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
    return out


def _sample_for_tree(segs, step=0.5):
    pts = []
    for x0, y0, x1, y1 in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-9:
            pts.append((x0, y0))
            continue
        n = max(1, int(math.ceil(L / step)))
        for i in range(n + 1):
            t = i / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return pts


def _tree(pts):
    if not pts:
        return None
    try:
        import numpy as np
        from scipy.spatial import cKDTree
        return cKDTree(np.asarray(pts, dtype=float))
    except ImportError:
        return ("linear", pts)


def _query_min(tree, points):
    if tree is None:
        return [float("inf")] * len(points)
    if isinstance(tree, tuple) and tree[0] == "linear":
        ref = tree[1]
        out = []
        for x, y in points:
            out.append(min((x - rx) ** 2 + (y - ry) ** 2 for rx, ry in ref) ** 0.5)
        return out
    import numpy as np
    dist, _ = tree.query(np.asarray(points, dtype=float), k=1, workers=-1)
    return [float(d) for d in (dist.tolist() if hasattr(dist, "tolist") else [dist])]


def partition_added(baseline_segs, recipe_segs, tol=ADDED_TOL_M):
    """Split recipe segments into added (far from baseline) vs shared."""
    tree = _tree(_sample_for_tree(baseline_segs))
    added, shared = [], []
    if not recipe_segs:
        return added, shared
    mids = [_mid(s) for s in recipe_segs]
    dist = _query_min(tree, mids) if tree is not None else [float("inf")] * len(recipe_segs)
    for s, d in zip(recipe_segs, dist):
        (added if d > tol else shared).append(s)
    return added, shared


def partition_lost(baseline_segs, recipe_segs, tol=ADDED_TOL_M):
    """Baseline segments with no nearby recipe ink."""
    tree = _tree(_sample_for_tree(recipe_segs))
    lost = []
    if not baseline_segs:
        return lost
    mids = [_mid(s) for s in baseline_segs]
    dist = _query_min(tree, mids) if tree is not None else [float("inf")] * len(baseline_segs)
    for s, d in zip(baseline_segs, dist):
        if d > tol:
            lost.append(s)
    return lost


# ---------------------------------------------------------------------------
# Endpoint snap graph
# ---------------------------------------------------------------------------

def _quantize(x, y, snap):
    return (int(round(x / snap)), int(round(y / snap)))


def build_snap_graph(segs, snap=SNAP_M):
    """Map snapped endpoints -> node ids; return nodes, ends, adj, lengths.

    nodes[id] = (x, y) average of snapped points
    edges = list of (a, b, length, seg_index)
    adj[id] = list of (other, length, seg_index)
    """
    buckets = {}
    for i, (x0, y0, x1, y1) in enumerate(segs):
        for x, y in ((x0, y0), (x1, y1)):
            buckets.setdefault(_quantize(x, y, snap), []).append((x, y))
    # Union nearby buckets (cells are snap x snap, so neighbours may be same point)
    # Already quantized; treat each cell as a node. To merge adjacent cells that
    # are actually within `snap`, union cells whose mean points are <= snap.
    cells = list(buckets)
    means = {}
    for c in cells:
        pts = buckets[c]
        means[c] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    parent = {c: c for c in cells}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cellset = set(cells)
    for i, j in cells:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nb = (i + di, j + dj)
                if nb in cellset and nb != (i, j):
                    mx, my = means[(i, j)]
                    nx, ny = means[nb]
                    if math.hypot(mx - nx, my - ny) <= snap * 1.01:
                        union((i, j), nb)
    roots = {}
    nodes = []
    for c in cells:
        r = find(c)
        if r not in roots:
            roots[r] = len(nodes)
            nodes.append([0.0, 0.0, 0])
        nid = roots[r]
        x, y = means[c]
        n = len(buckets[c])
        nodes[nid][0] += x * n
        nodes[nid][1] += y * n
        nodes[nid][2] += n
    coords = []
    for x, y, n in nodes:
        coords.append((x / n, y / n) if n else (0.0, 0.0))

    def node_of(x, y):
        return roots[find(_quantize(x, y, snap))]

    adj = [[] for _ in coords]
    edges = []
    for si, (x0, y0, x1, y1) in enumerate(segs):
        a, b = node_of(x0, y0), node_of(x1, y1)
        L = _seg_len(segs[si])
        edges.append((a, b, L, si))
        if a != b:
            adj[a].append((b, L, si))
            adj[b].append((a, L, si))
    return coords, edges, adj


def _degree(adj):
    return [len(nbrs) for nbrs in adj]


def _components_from_adj(adj, allowed_nodes=None):
    n = len(adj)
    ok = set(range(n) if allowed_nodes is None else allowed_nodes)
    seen = set()
    comps = []
    for s in list(ok):
        if s in seen:
            continue
        stack = [s]
        seen.add(s)
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _, _ in adj[u]:
                if v in ok and v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def cyclomatic(n_nodes, edges, allowed_nodes=None, allowed_segs=None):
    """E - V + C on a subgraph (loops, not counting self-loops as walking)."""
    if allowed_nodes is None:
        nodes = set(range(n_nodes))
    else:
        nodes = set(allowed_nodes)
    ecount = 0
    adj = [[] for _ in range(n_nodes)]
    for a, b, L, si in edges:
        if allowed_segs is not None and si not in allowed_segs:
            continue
        if a in nodes and b in nodes and a != b:
            # unique undirected
            adj[a].append(b)
            ecount += 1
    # components among nodes that actually appear
    used = set()
    for a, b, L, si in edges:
        if allowed_segs is not None and si not in allowed_segs:
            continue
        if a in nodes and b in nodes:
            used.add(a)
            used.add(b)
    # isolated vertices in allowed_nodes that have no edges don't form loops
    c = 0
    seen = set()
    for s in used:
        if s in seen:
            continue
        c += 1
        stack = [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    v = len(used)
    return max(0, ecount - v + c), ecount, v, c


def _bfs_reaches(adj, start, goals, only_seg=None, max_hops=10_000):
    """Shortest hop-path from start to any goal, optionally only via some segs."""
    goals = set(goals)
    if start in goals:
        return 0.0, start
    seen = {start}
    q = deque([(start, 0.0)])
    hops = 0
    while q and hops < max_hops:
        u, dist = q.popleft()
        hops += 1
        for v, L, si in adj[u]:
            if only_seg is not None and si not in only_seg:
                continue
            if v in seen:
                continue
            nd = dist + L
            if v in goals:
                return nd, v
            seen.add(v)
            q.append((v, nd))
    return None, None


# ---------------------------------------------------------------------------
# PDF text (optional)
# ---------------------------------------------------------------------------

MATCHLINE_RE = re.compile(r"MATCH\s*-?\s*LINE", re.I)
TITLE_RE = re.compile(
    r"\b(SHEET|SCALE|TITLE|PROJECT|RIGHT\s+OF\s+WAY|"
    r"PLAN\s+SHEET|VICINITY|REVISION|N\.?C\.?D\.?O\.?T|DRAWN|CHECKED)\b",
    re.I,
)
SHEETNO_RE = re.compile(r"\bSHEET\b|\bOF\s+\d+\b", re.I)
# N 12°34' E, 12°34'15", S 05 00 00 W, etc.
BEARING_RE = re.compile(
    r"(?<![A-Z])[NS]\s*\d{1,3}\s*[°\s-]\s*\d{1,2}|[NS]\d{1,3}°|\d{1,3}°\s*\d{1,2}['′]",
    re.I,
)
DIST_RE = re.compile(r"\d+\.\d{1,3}\s*['′]|[0-9]+\.[0-9]+\s*(FT|M)\b", re.I)


def _pt2m(plot_scale):
    return 25.4 / 72.0 / 1000.0 * float(plot_scale)


def load_page_words(pdf_path, page_index, plot_scale=250.0):
    """Return a list of {text, x, y, x0,y0,x1,y1} in plan metres (north-up)."""
    try:
        import fitz
    except ImportError:
        return []
    if not pdf_path:
        return []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return []
    try:
        if page_index is None or page_index < 0 or page_index >= doc.page_count:
            return []
        page = doc[page_index]
        h_pt = page.rect.height
        s = _pt2m(plot_scale)
        words = []
        for w in page.get_text("words") or []:
            x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
            # PDF y is down; plat2json: y_m = (h_pt - ypt) * pt2m
            cx_pt, cy_pt = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            words.append({
                "text": text,
                "x": cx_pt * s,
                "y": (h_pt - cy_pt) * s,
                "x0": x0 * s,
                "y0": (h_pt - y1) * s,  # top in PDF -> higher y in metres? y0 pdf is top
                "x1": x1 * s,
                "y1": (h_pt - y0) * s,
            })
        return words
    finally:
        doc.close()


def _near_ink(words, segs, radius):
    if not words or not segs:
        return [False] * len(words)
    tree = _tree(_sample_for_tree(segs, step=max(0.5, radius / 2)))
    dist = _query_min(tree, [(w["x"], w["y"]) for w in words]) if tree else [float("inf")] * len(words)
    return [d <= radius for d in dist]


# ---------------------------------------------------------------------------
# Matchline-like long axis-aligned interface
# ---------------------------------------------------------------------------

def matchline_geometry(baseline_segs, added_segs, min_len=20.0, angle_tol_deg=8.0):
    """Long nearly-axis-aligned segment on the interface, core on one side only.

    Returns (found, length, orientation) where orientation is 'h' or 'v'.
    """
    if not baseline_segs or not added_segs:
        return False, 0.0, None
    # Candidate: long AA segments in either set, near the other set.
    added_tree = _tree(_sample_for_tree(added_segs, step=1.0))
    base_tree = _tree(_sample_for_tree(baseline_segs, step=1.0))
    best = (False, 0.0, None)
    rad = 3.0  # how close the two sides must be to the line
    for segs, other_tree, self_tree, side in (
        (baseline_segs, added_tree, base_tree, "base"),
        (added_segs, base_tree, added_tree, "added"),
    ):
        for s in segs:
            L = _seg_len(s)
            if L < min_len:
                continue
            dx, dy = s[2] - s[0], s[3] - s[1]
            ang = abs(math.degrees(math.atan2(abs(dy), abs(dx))))  # 0 = horiz, 90 = vert
            if ang <= angle_tol_deg:
                ori = "h"
            elif ang >= 90 - angle_tol_deg:
                ori = "v"
            else:
                continue
            # sample points a short offset to each side; ask which side has
            # baseline vs added ink.
            if ori == "h":
                n = (0.0, 1.0)
            else:
                n = (1.0, 0.0)
            # midpoints along the segment, offset ±2 m
            samples = []
            nstep = max(2, int(L / 5.0))
            for i in range(nstep + 1):
                t = i / nstep
                x = s[0] + t * (s[2] - s[0])
                y = s[1] + t * (s[3] - s[1])
                samples.append((x, y))
            plus = [(x + 2 * n[0], y + 2 * n[1]) for x, y in samples]
            minus = [(x - 2 * n[0], y - 2 * n[1]) for x, y in samples]
            # how many offset samples sit near baseline vs added
            def _frac_near(tree, pts, r=rad):
                if tree is None:
                    return 0.0
                d = _query_min(tree, pts)
                return sum(1 for x in d if x <= r) / len(pts)

            b_plus, b_minus = _frac_near(base_tree, plus), _frac_near(base_tree, minus)
            a_plus, a_minus = _frac_near(added_tree, plus), _frac_near(added_tree, minus)
            # core on one side only, added on the other
            core_one = (b_plus >= 0.4 and b_minus < 0.15) or (b_minus >= 0.4 and b_plus < 0.15)
            added_other = (
                (b_plus >= 0.4 and a_minus >= 0.4 and a_plus < 0.3)
                or (b_minus >= 0.4 and a_plus >= 0.4 and a_minus < 0.3)
            )
            if core_one and added_other and L > best[1]:
                best = (True, L, ori)
    return best



def _iter_matchline_marks(words):
    """Yield (ori, x, y, text) for MATCHLINE / MATCH LINE marks.

    `ori` is 'v' if the word box is taller than it is wide (text running
    along a vertical matchline), else 'h'.
    """
    n = len(words or [])
    i = 0
    while i < n:
        t = (words[i]["text"] or "")
        tu = t.upper().replace(" ", "")
        used = 1
        if MATCHLINE_RE.search(t) or tu == "MATCHLINE":
            w = words[i]
        elif tu == "MATCH" and i + 1 < n and words[i + 1]["text"].upper().startswith("LINE"):
            # combine the two boxes
            w2 = words[i + 1]
            w = dict(words[i])
            w["text"] = w["text"] + " " + w2["text"]
            w["x0"] = min(w["x0"], w2["x0"]); w["x1"] = max(w["x1"], w2["x1"])
            w["y0"] = min(w["y0"], w2["y0"]); w["y1"] = max(w["y1"], w2["y1"])
            w["x"] = (w["x0"] + w["x1"]) / 2.0
            w["y"] = (w["y0"] + w["y1"]) / 2.0
            used = 2
        else:
            i += 1
            continue
        dx = abs(w["x1"] - w["x0"])
        dy = abs(w["y1"] - w["y0"])
        ori = "v" if dy >= dx else "h"
        yield ori, w["x"], w["y"], w["text"]
        i += used


def _weighted_mids(segs, step=2.0):
    pts, wts = [], []
    for s in segs:
        L = _seg_len(s)
        n = max(1, int(math.ceil(L / step)))
        for i in range(n):
            t = (i + 0.5) / n
            pts.append((s[0] + t * (s[2] - s[0]), s[1] + t * (s[3] - s[1])))
            wts.append(L / n)
    return pts, wts


def frac_added_beyond_matchline(words, baseline_segs, added_segs, on_line_m=3.0):
    """Max, over MATCHLINE marks, of the fraction of added length that
    lies on the opposite side of the mark from the baseline centroid.

    Returns (frac, n_marks, best_ori). 0.0 when there is no mark or no added ink.
    """
    marks = list(_iter_matchline_marks(words or []))
    if not marks or not added_segs or not baseline_segs:
        return 0.0, len(marks), None
    bpts, bws = _weighted_mids(baseline_segs)
    apts, aws = _weighted_mids(added_segs)
    if not bws or not aws:
        return 0.0, len(marks), None
    bsum = sum(bws)
    bx = sum(p[0] * w for p, w in zip(bpts, bws)) / bsum
    by = sum(p[1] * w for p, w in zip(bpts, bws)) / bsum
    best_frac, best_ori = 0.0, None

    def signed(ori, cx, cy, x, y):
        return (x - cx) if ori == "v" else (y - cy)

    def side_mass(pts, wts, ori, cx, cy):
        pos = neg = on = 0.0
        for (x, y), w in zip(pts, wts):
            s = signed(ori, cx, cy, x, y)
            if abs(s) <= on_line_m:
                on += w
            elif s > 0:
                pos += w
            else:
                neg += w
        return pos, neg, on

    for ori, cx, cy, _txt in marks:
        bp, bn, _ = side_mass(bpts, bws, ori, cx, cy)
        ap, an, ao = side_mass(apts, aws, ori, cx, cy)
        base_pos = bp >= bn
        added_tot = ap + an + ao
        if added_tot <= 1e-9:
            continue
        beyond = (an if base_pos else ap) / added_tot
        if beyond > best_frac:
            best_frac, best_ori = beyond, ori
    return best_frac, len(marks), best_ori


# ---------------------------------------------------------------------------
# Feature bundle
# ---------------------------------------------------------------------------

def selfcheck_features(baseline, recipe, pdf_path=None, page=None,
                       plot_scale=250.0, tol=ADDED_TOL_M, snap=SNAP_M,
                       words=None):
    """Return a plain dict of key-free features describing added linework."""
    bsegs = _seg_list(baseline)
    rsegs = _seg_list(recipe)
    added, shared = partition_added(bsegs, rsegs, tol=tol)
    lost = partition_lost(bsegs, rsegs, tol=tol)
    add_len = sum(_seg_len(s) for s in added)
    lost_len = sum(_seg_len(s) for s in lost)
    base_len = sum(_seg_len(s) for s in bsegs) or 1e-9

    feats = {
        "n_added": len(added),
        "n_lost": len(lost),
        "added_length": round(add_len, 4),
        "lost_length": round(lost_len, 4),
        "added_length_ratio": round(add_len / base_len, 4),
        "frac_added_connected": 1.0,  # default when nothing added
        "frac_added_isolated": 0.0,
        "n_added_components": 0,
        "n_isolated_components": 0,
        "n_touching_components": 0,
        "cycle_gain_core": 0,
        "cycle_gain_isolated": 0,
        "n_dangler_pairs_closed": 0,
        "n_baseline_danglers": 0,
        "has_matchline_text": False,
        "n_matchline_hits": 0,
        "frac_added_beyond_matchline": 0.0,
        "n_matchline_marks": 0,
        "matchline_beyond_ori": None,
        "has_title_text": False,
        "n_title_hits": 0,
        "n_label_hits_added": 0,
        "frac_added_near_label": 0.0,
        "has_matchline_geometry": False,
        "matchline_geometry_len": 0.0,
        "matchline_geometry_ori": None,
    }

    if not added:
        return feats

    # Combined graph: baseline segs then added segs, so we can mark which
    # nodes are "core" (incident to a baseline seg).
    combined = list(bsegs) + list(added)
    coords, edges, adj = build_snap_graph(combined, snap=snap)
    n_base = len(bsegs)
    core_nodes = set()
    added_seg_ids = set()
    for a, b, L, si in edges:
        if si < n_base:
            core_nodes.add(a)
            core_nodes.add(b)
        else:
            added_seg_ids.add(si)

    # Walk added-only adjacency to get added components, then see if they
    # touch a core node.
    added_adj_nodes = set()
    for a, b, L, si in edges:
        if si in added_seg_ids:
            added_adj_nodes.add(a)
            added_adj_nodes.add(b)
    # BFS on added edges only
    added_only_adj = [[] for _ in coords]
    for a, b, L, si in edges:
        if si in added_seg_ids and a != b:
            added_only_adj[a].append((b, L, si))
            added_only_adj[b].append((a, L, si))

    seen = set()
    touching_len = 0.0
    isolated_len = 0.0
    n_iso = n_touch = 0
    touching_segs = set()
    isolated_segs = set()
    for s in added_adj_nodes:
        if s in seen:
            continue
        stack = [s]
        seen.add(s)
        comp_nodes = []
        while stack:
            u = stack.pop()
            comp_nodes.append(u)
            for v, _, _ in added_only_adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        # length of added segs in this component
        comp_segs = set()
        clen = 0.0
        for u in comp_nodes:
            for v, L, si in added_only_adj[u]:
                if si not in comp_segs and si in added_seg_ids:
                    comp_segs.add(si)
                    clen += L
        touches = any(n in core_nodes for n in comp_nodes)
        if touches:
            n_touch += 1
            touching_len += clen
            touching_segs |= comp_segs
        else:
            n_iso += 1
            isolated_len += clen
            isolated_segs |= comp_segs

    total_add = touching_len + isolated_len
    if total_add <= 1e-9:
        # added segs collapsed to a single snapped node; treat as connected
        # if that node is core, else isolated
        frac_conn = 1.0 if (added_adj_nodes & core_nodes) else 0.0
    else:
        frac_conn = touching_len / total_add
    feats["frac_added_connected"] = round(frac_conn, 4)
    feats["frac_added_isolated"] = round(1.0 - frac_conn, 4)
    feats["n_added_components"] = n_touch + n_iso
    feats["n_isolated_components"] = n_iso
    feats["n_touching_components"] = n_touch

    # Cycle gain: baseline-only vs (baseline + touching added) vs isolated added
    base_ids = set(range(n_base))
    cyc_base, _, _, _ = cyclomatic(len(coords), edges, allowed_segs=base_ids)
    cyc_core, _, _, _ = cyclomatic(
        len(coords), edges, allowed_segs=base_ids | {si for si in touching_segs}
    )
    cyc_iso, _, _, _ = cyclomatic(
        len(coords), edges, allowed_segs={si for si in isolated_segs}
    )
    feats["cycle_gain_core"] = int(cyc_core - cyc_base)
    feats["cycle_gain_isolated"] = int(cyc_iso)

    # Dangler-pair closure: baseline degree-1 nodes that reach a *different*
    # baseline dangler walking only through added edges.
    base_only_adj = [[] for _ in coords]
    for a, b, L, si in edges:
        if si < n_base and a != b:
            base_only_adj[a].append((b, L, si))
            base_only_adj[b].append((a, L, si))
    danglers = [i for i in range(len(coords))
                if i in core_nodes and len(base_only_adj[i]) == 1]
    feats["n_baseline_danglers"] = len(danglers)
    closed = 0
    seen_pairs = set()
    dangler_set = set(danglers)
    for d in danglers:
        # must have an added edge leaving d
        if not any(si in added_seg_ids for _, _, si in added_only_adj[d]):
            continue
        dist, dest = _bfs_reaches(added_only_adj, d, dangler_set - {d})
        if dest is not None:
            pair = (min(d, dest), max(d, dest))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                closed += 1
    feats["n_dangler_pairs_closed"] = closed

    # Matchline-like geometry
    found, mlen, ori = matchline_geometry(bsegs, added)
    feats["has_matchline_geometry"] = bool(found)
    feats["matchline_geometry_len"] = round(mlen, 3)
    feats["matchline_geometry_ori"] = ori

    # PDF text near added vs baseline ink
    if words is None and pdf_path:
        words = load_page_words(pdf_path, page if page is not None else 0,
                                plot_scale=plot_scale)
    if words:
        near_added = _near_ink(words, added, radius=4.0)
        near_base = _near_ink(words, bsegs, radius=4.0)
        # "in the added slab": closer to / only near added ink
        in_slab = []
        for w, na, nb in zip(words, near_added, near_base):
            in_slab.append(na and not nb)
        n_match = n_title = n_label = 0
        for w, slab in zip(words, in_slab):
            if not slab:
                continue
            t = w["text"]
            if MATCHLINE_RE.search(t) or MATCHLINE_RE.search(t.replace(" ", "")):
                n_match += 1
            if TITLE_RE.search(t) or SHEETNO_RE.search(t):
                n_title += 1
            if BEARING_RE.search(t) or DIST_RE.search(t):
                n_label += 1
        # also catch "MATCHLINE" as a single token already handled
        feats["has_matchline_text"] = n_match > 0
        feats["n_matchline_hits"] = n_match
        feats["has_title_text"] = n_title > 0
        feats["n_title_hits"] = n_title
        feats["n_label_hits_added"] = n_label
        # fraction of added length near a bearing/distance label
        if n_label and added:
            label_pts = [(w["x"], w["y"]) for w, slab in zip(words, in_slab)
                         if slab and (BEARING_RE.search(w["text"]) or DIST_RE.search(w["text"]))]
            if label_pts:
                tree = _tree(label_pts)
                # sample added ink, count near a label (8 m)
                samples = _sample_for_tree(added, step=1.0)
                d = _query_min(tree, samples) if tree else [float("inf")] * len(samples)
                feats["frac_added_near_label"] = round(
                    sum(1 for x in d if x <= 8.0) / max(len(samples), 1), 4
                )
            else:
                feats["frac_added_near_label"] = 0.0
        else:
            feats["frac_added_near_label"] = 0.0

        beyond, nmarks, ori = frac_added_beyond_matchline(words, bsegs, added)
        feats["frac_added_beyond_matchline"] = round(beyond, 4)
        feats["n_matchline_marks"] = nmarks
        feats["matchline_beyond_ori"] = ori
        if beyond > 0 and nmarks:
            # A mark that actually splits added ink is also a text hit.
            if beyond >= 0.25:
                feats["has_matchline_text"] = True
                feats["n_matchline_hits"] = max(feats["n_matchline_hits"], nmarks)

    return feats


def decide_primary(features, disagreed=True):
    """Return (primary, needs_human, why_list, confidence).

    Conservative, high-precision auto-picks (train half, SPLIT_SEED):

    * Publish **baseline** (no flag) when most of the added ink sits on
      the far side of a MATCHLINE from the baseline centroid, or when
      the added ink is mostly a separate component with no core-closure.
    * Publish **recipe** (no flag) when the added ink is attached to the
      core, shows a closure or annotation signal, does *not* cross a
      matchline, and does *not* carry title-block / SHEET / PROJECT /
      SCALE text (that pattern is shared by neighbouring-panel
      regressions and is left for a human).
    * Otherwise **flag** and keep baseline as the published geometry.
    """
    if not disagreed:
        return PRIMARY_BASELINE, False, ["geometries_agree"], "high"

    if not features or features.get("n_added", 0) == 0:
        return PRIMARY_BASELINE, True, ["disagree_without_added_ink"], "low"

    why = []
    frac_conn = features.get("frac_added_connected", 0.0)
    frac_iso = features.get("frac_added_isolated", 0.0)
    cyc_core = features.get("cycle_gain_core", 0)
    cyc_iso = features.get("cycle_gain_isolated", 0)
    closed = features.get("n_dangler_pairs_closed", 0)
    beyond = features.get("frac_added_beyond_matchline", 0.0)
    match_txt = bool(features.get("has_matchline_text"))
    title_txt = bool(features.get("has_title_text"))
    match_geom = bool(features.get("has_matchline_geometry"))
    labels = features.get("n_label_hits_added", 0)
    frac_lab = features.get("frac_added_near_label", 0.0)
    closure = (cyc_core > 0) or (closed > 0)
    continuation = frac_conn >= RECIPE_MIN_CONNECTED and frac_iso <= RECIPE_MAX_ISOLATED

    if frac_conn >= RECIPE_MIN_CONNECTED:
        why.append(f"added_connected={frac_conn:.2f}")
    if closure:
        why.append(f"core_closure cycles={cyc_core} danglers={closed}")
    if labels or frac_lab >= 0.15:
        why.append(f"labels_in_added n={labels} frac={frac_lab:.2f}")
    if beyond > 0:
        why.append(f"beyond_matchline={beyond:.2f}")
    if match_txt and beyond < 0.25:
        why.append("matchline_text_in_added")
    if title_txt:
        why.append("title/sheet/scale/project_text_in_added")
    if match_geom:
        why.append(f"matchline_geometry len={features.get('matchline_geometry_len')}")
    if frac_iso >= BASELINE_MIN_ISOLATED:
        why.append(f"added_isolated={frac_iso:.2f}")
    if cyc_iso > 0:
        why.append(f"isolated_cycles={cyc_iso}")

    # Strong other-panel: added ink is past a matchline, or a detached
    # component with no core-closure.
    baseline_ok = (
        beyond >= BASELINE_MIN_BEYOND_MATCHLINE
        or (frac_iso >= BASELINE_MIN_ISOLATED and not closure)
    )
    # Strong continuation of *this* plan: attached, some closure or
    # labels, not past a matchline, no title-block text in the added slab.
    recipe_ok = (
        continuation
        and (closure or frac_lab >= 0.15 or labels >= 2)
        and beyond <= RECIPE_MAX_BEYOND_MATCHLINE
        and not title_txt
    )

    if baseline_ok and not recipe_ok:
        return PRIMARY_BASELINE, False, why or ["other_panel"], "high"
    if recipe_ok and not baseline_ok:
        return PRIMARY_RECIPE, False, why or ["continuation"], "high"
    if recipe_ok and baseline_ok:
        # Conflicting high-confidence signals: do not auto-pick.
        return PRIMARY_BASELINE, True, why + ["conflicting_signals"], "low"
    return PRIMARY_BASELINE, True, why + ["undecided"], "low"
