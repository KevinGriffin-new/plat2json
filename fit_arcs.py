"""Fit true arcs from the polyline plan.

Chain the line segments into connected polylines (through degree-2 nodes), then
per chain: unbiased Taubin algebraic circle-fit with RMS radial error. Low
residual + sane radius + real angular sweep => emit an Arc (center, radius,
start/end deg) the way LS_IMPORTPLAN expects; otherwise keep the chain as line
segments.

Besides the legacy "lines"/"arcs" lists, every chain is also written to
"polylines" as an ordered vertex chain where an arc becomes two vertices with a
bulge (= tan(sweep/4), CCW positive, on the segment's FIRST vertex) - the form
a polyline-aware importer turns into one LWPolyline. The bulge vertices are
computed from the SAME rounded values as the matching "arcs" entry, so such an
importer can recognize the legacy entries as duplicates and skip them.
"""
import argparse, json, math, os
import numpy as np


def fit_circle(P):
    """Centered Taubin algebraic circle fit + RMS radial residual from r.

    Avoids Kasa's radius-shrinking bias on short arcs and uses RMS error from
    the fitted radius (not std around the mean radius). Returns
    (cx, cy, r, resid); degenerate / collinear inputs yield r=inf, resid=inf.
    """
    P = np.asarray(P, dtype=float)
    if len(P) < 3:
        return 0.0, 0.0, float("inf"), float("inf")
    mx, my = float(P[:, 0].mean()), float(P[:, 1].mean())
    u = P[:, 0] - mx
    v = P[:, 1] - my
    z = u * u + v * v
    mz = float(z.mean())
    if mz <= 1e-18:
        return mx, my, float("inf"), float("inf")
    # Taubin constraint (4*mz*A^2 + B^2 + C^2 = 1) diagonalizes in centered
    # coordinates; solve via smallest right singular vector of W = Z * N^(-1/2).
    scale_a = 1.0 / (2.0 * math.sqrt(mz))
    W = np.column_stack(((z - mz) * scale_a, u, v))
    _, _, vt = np.linalg.svd(W, full_matrices=False)
    w = vt[-1]
    A = float(w[0] * scale_a)
    B = float(w[1])
    C = float(w[2])
    if abs(A) <= 1e-12:
        return mx, my, float("inf"), float("inf")
    uc = -B / (2.0 * A)
    vc = -C / (2.0 * A)
    cx, cy = mx + uc, my + vc
    r = math.sqrt(max(uc * uc + vc * vc + mz, 0.0))
    dists = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    resid = float(np.sqrt(np.mean((dists - r) ** 2)))
    return cx, cy, r, resid


def merge_cocircular(chains, tol=0.5, resid_max=0.35, r_min=2.0, r_max=400.0):
    """Greedily join adjacent chains that lie on the SAME circle into whole arcs.
    A boundary curve is split into partial-arc polylines wherever a lot line meets
    it; each fragment fits the right radius but only a slice of the sweep. Seed
    from a curved fragment (>=4 pts), then at each end absorb any unused
    neighbouring chain (including <4-pt fragments appearing earlier in `chains`)
    iff the combined points still circle-fit with low residual and a valid radius.
    Two-pass so short fragments are never marked used before a seed can absorb them."""
    items = [np.asarray(c, float) for c in chains if len(c) >= 2]
    used = [False] * len(items)
    tol2 = tol * tol

    def near(p, q):
        return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 <= tol2

    out = []
    # Pass 1: grow every valid >=4-point seed arc, absorbing any unused neighbor.
    for i, ci in enumerate(items):
        if used[i] or len(ci) < 4:
            continue
        _, _, r, resid = fit_circle(ci)
        if not (resid <= resid_max and r_min <= r <= r_max):
            continue  # leave unused so an adjacent seed arc may still absorb it
        merged = ci
        used[i] = True
        grew = True
        while grew:
            grew = False
            for j, cj in enumerate(items):
                if used[j]:
                    continue
                a0, a1 = merged[0], merged[-1]
                cand = None
                for (pa, pb, where, rev) in (
                        (a1, cj[0], "app", False), (a1, cj[-1], "app", True),
                        (a0, cj[-1], "pre", False), (a0, cj[0], "pre", True)):
                    if near(pa, pb):
                        cj2 = cj[::-1] if rev else cj
                        cand = np.vstack([merged, cj2] if where == "app" else [cj2, merged])
                        break
                if cand is None:
                    continue
                # Gate on cj's OWN curvature when it has >=3 pts (rejects straight
                # lot lines that meet the arc at a junction), then require the
                # combined fit to stay tight.
                if len(cj) >= 3:
                    _, _, rj, rij = fit_circle(cj)
                    if rj > r_max or rij > resid_max:
                        continue
                _, _, rr, rid = fit_circle(cand)
                if rid <= resid_max and r_min <= rr <= r_max:
                    merged = cand
                    used[j] = True
                    grew = True
        out.append(merged)

    # Pass 2: keep all remaining unabsorbed chains unchanged.
    for i, ci in enumerate(items):
        if not used[i]:
            out.append(ci)
    return out


def _rechain_from_lines(raw_lines, tol):
    segs = [(L[0], L[1], L[2], L[3]) for L in raw_lines]
    nodes = []

    def node_id(p):
        for i, q in enumerate(nodes):
            if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 <= tol * tol:
                return i
        nodes.append(p)
        return len(nodes) - 1

    adj = {}
    for si, (x0, y0, x1, y1) in enumerate(segs):
        a, b = node_id((x0, y0)), node_id((x1, y1))
        if a == b:
            continue
        adj.setdefault(a, []).append((b, si))
        adj.setdefault(b, []).append((a, si))
    deg = {k: len(v) for k, v in adj.items()}

    # trace maximal chains starting at junctions/endpoints (deg != 2)
    used = set()
    chains = []
    for n in [k for k in adj if deg[k] != 2]:
        for nb, si in adj[n]:
            if si in used:
                continue
            used.add(si)
            seq = [nodes[n], nodes[nb]]
            cur, prev = nb, si
            while deg.get(cur, 0) == 2:
                nxt = [(x, s) for x, s in adj[cur] if s != prev and s not in used]
                if not nxt:
                    break
                x, s = nxt[0]
                used.add(s)
                seq.append(nodes[x])
                cur, prev = x, s
            chains.append(np.array(seq, float))
    return chains


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit true arcs from a geometry plan-JSON.")
    ap.add_argument("inp", nargs="?", default="epp12345_plan.json", help="input plan-JSON")
    ap.add_argument("out", nargs="?", default="epp12345_plan_arcs.json", help="output plan-JSON")
    ap.add_argument("--tol", type=float, default=0.5, help="endpoint-merge tolerance (m)")
    ap.add_argument("--resid-max", type=float, default=0.35, help="max circle-fit residual for an arc (m)")
    ap.add_argument("--r-min", type=float, default=2.0)
    ap.add_argument("--r-max", type=float, default=400.0)
    ap.add_argument("--sweep-min", type=float, default=12.0, help="min angular sweep (deg)")
    ap.add_argument("--no-preview", action="store_true", help="skip the PNG preview")
    ap.add_argument("--rechain", action="store_true",
                    help="ignore the tracer's ordered 'polylines' and re-chain from raw lines")
    ap.add_argument("--merge-arcs", action=argparse.BooleanOptionalAction, default=True,
                    help="co-circular merge: greedily join adjacent same-circle chains "
                         "across junctions into whole arcs before fitting (default on)")
    args = ap.parse_args(argv)

    with open(args.inp, encoding="utf-8") as f:
        plan = json.load(f)

    if plan.get("polylines") and not args.rechain:
        chains = [np.array([p[:2] for p in pl[:-1]], float) for pl in plan["polylines"]]
        print(f"using {len(chains)} ordered polylines from the tracer")
    else:
        chains = _rechain_from_lines(plan["lines"], args.tol)

    if args.merge_arcs:
        before = len(chains)
        chains = merge_cocircular(
            chains, tol=args.tol, resid_max=args.resid_max,
            r_min=args.r_min, r_max=args.r_max,
        )
        print(f"co-circular merge: {before} -> {len(chains)} chains")

    lines, arcs, polylines = [], [], []
    nfit = 0
    for P in chains:
        is_arc = False
        if len(P) >= 4:
            cx, cy, r, resid = fit_circle(P)
            if resid <= args.resid_max and args.r_min <= r <= args.r_max:
                ang = np.degrees(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
                unang = np.unwrap(np.radians(ang))
                sweep = math.degrees(abs(unang[-1] - unang[0]))
                if args.sweep_min <= sweep <= 350:
                    s, e = math.degrees(unang[0]), math.degrees(unang[-1])
                    if e < s:  # ensure CCW start->end
                        s, e = e, s
                    cxr, cyr, rr = round(cx, 4), round(cy, 4), round(r, 4)
                    sd, ed = round(s, 3), round(e, 3)
                    arcs.append([cxr, cyr, rr, sd, ed, "PROPERTY_LINE"])
                    # Chain form of the SAME arc, from the same rounded values, so
                    # polyline-aware importers can match + skip the arcs entry.
                    sr, er = math.radians(sd), math.radians(ed)
                    a = [round(cxr + rr * math.cos(sr), 4), round(cyr + rr * math.sin(sr), 4)]
                    b = [round(cxr + rr * math.cos(er), 4), round(cyr + rr * math.sin(er), 4)]
                    bulge = round(math.tan((er - sr) / 4), 6)
                    polylines.append([a + [bulge], b, "PROPERTY_LINE"])
                    is_arc = True
                    nfit += 1
        if not is_arc:
            polylines.append([[round(x, 4), round(y, 4)] for x, y in P] + ["PROPERTY_LINE"])
            for i in range(len(P) - 1):
                lines.append([round(P[i, 0], 4), round(P[i, 1], 4),
                              round(P[i + 1, 0], 4), round(P[i + 1, 1], 4), "PROPERTY_LINE"])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"lines": lines, "arcs": arcs, "circles": [], "texts": [],
                   "polylines": polylines}, f)
    print(f"chains: {len(chains)}  arcs fitted: {nfit}  lines: {len(lines)}")
    for a in arcs:
        print(f"  arc  center=({a[0]:.1f},{a[1]:.1f})  r={a[2]:.2f}m  {a[3]:.1f}->{a[4]:.1f} deg")

    # preview: lines black, arcs red (sampled)
    if not args.no_preview and (lines or arcs):
        import cv2
        allx = [c for L in lines for c in (L[0], L[2])] + [a[0] for a in arcs]
        ally = [c for L in lines for c in (L[1], L[3])] + [a[1] for a in arcs]
        S = 4.0
        minx, miny = min(allx), min(ally)
        Wc = int((max(allx) - minx) * S) + 40
        Hc = int((max(ally) - miny) * S) + 40
        cv = np.full((Hc, Wc, 3), 255, np.uint8)

        def px(x, y):
            return (int((x - minx) * S) + 20, Hc - (int((y - miny) * S) + 20))

        for X0, Y0, X1, Y1, _ in lines:
            cv2.line(cv, px(X0, Y0), px(X1, Y1), (30, 30, 30), 1, cv2.LINE_AA)
        for cx, cy, r, s, e, _ in arcs:
            ts = np.radians(np.linspace(s, e, 40))
            pts = [px(cx + r * math.cos(t), cy + r * math.sin(t)) for t in ts]
            for i in range(len(pts) - 1):
                cv2.line(cv, pts[i], pts[i + 1], (0, 0, 220), 2, cv2.LINE_AA)
        prev = os.path.splitext(args.out)[0] + "_preview.png"
        cv2.imwrite(prev, cv)
        print(f"preview -> {prev}")


if __name__ == "__main__":
    main()
