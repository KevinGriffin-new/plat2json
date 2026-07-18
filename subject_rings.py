"""subject_rings.py - heavy-outline ring extractor for survey sheets.

The drawing convention "subject parcel = HEAVY (often dashed) border" is
machine-usable: a stroke-width filter (erode keeps only thick strokes)
isolates the subject band, a morphological close bridges the dashes, and the
inner contours of the closed band are the subject rings. Rings are then
MANHATTAN-REGULARIZED (grid-aligned sheets), offset outward by half the band
width (per-edge normal via interior test), and de-bumped with the PERSISTENCE
discriminator: a text-blob bump is short along the edge and RETURNS to the
prior level; a genuine boundary jog's new level PERSISTS. Depth thresholds
cannot separate bumps (2.4-3.6 m here) from a 3.014 m jog; persistence can.

Born in the BCP33476 rezoning-sheet session (STATUS iteration 32); the
close-kernel/jog interaction is the known last-mile issue - see STATUS.

    python subject_rings.py PDF --page N [--dpi 300] [--plot-scale 750]
                            [--roi 0.20,0.25,0.94,0.95] [--out rings.json]
"""
import argparse, json, math, os
import cv2
import fitz
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--page", type=int, default=0)
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--plot-scale", type=float, default=750.0)
ap.add_argument("--roi", default="0.20,0.25,0.94,0.95")
ap.add_argument("--close", type=int, default=15, help="dash-bridge close kernel px")
ap.add_argument("--out", default="subject_rings.json")
ap.add_argument("--mask-out", default=None, help="write the heavy mask PNG here")
a = ap.parse_args()

SP = os.getcwd()
DPI, PLOT = a.dpi, a.plot_scale
SC = DPI / 72.0
PT2M = 25.4 / 72 / 1000 * PLOT

page = fitz.open(a.pdf)[a.page]
h_pt = page.rect.height
pix = page.get_pixmap(dpi=DPI, colorspace=fitz.csGRAY)
g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
_, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# ROI: the drawing area (drop title/margins)
H, W = bw.shape
fx0, fy0, fx1, fy1 = (float(v) for v in a.roi.split(","))
x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)
roi = np.zeros_like(bw)
roi[y0:y1, x0:x1] = bw[y0:y1, x0:x1]

# stroke-width filter: heavy border strokes survive a deep erosion
er = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
# text-blob rejection: bold TEXT also survives the erosion, but erodes to
# COMPACT blobs (letters ~15-25 px, aspect ~1) while heavy linework erodes to
# elongated traces (dashes 15-30 px long but thin). Letting text blobs into
# the band lets the close() weld them onto boundary lines — that is what
# fused the 3.014 m jog on BCP33476 p15 (STATUS iter 32 last-mile (a)).
# Keep a component iff it is long OR elongated; drop compact glyphs.
n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(er, 8)
keep = np.zeros_like(er)
for ci in range(1, n_cc):
    _, _, w, h, _ = stats[ci]
    mx, mn = max(w, h), max(1, min(w, h))
    if mx >= 40 or mx / mn >= 2.2:
        keep[lab == ci] = 255
er = keep
heavy = cv2.dilate(er, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=3)
# bridge the dash gaps
heavy = cv2.morphologyEx(heavy, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.close, a.close)))
if a.mask_out: cv2.imwrite(a.mask_out, 255 - heavy)

# rings = inner contours of the closed heavy bands, MANHATTAN-REGULARIZED
# (the drawing is grid-aligned; snapping H/V runs to their medians absorbs
# dash-bridge wiggle), then offset outward by half the band width to move
# from the inner edge to the stroke centreline.
def manhattan(poly):
    """poly: Nx2 px. Classify edges H/V, group runs, snap to medians."""
    n = len(poly)
    cls = []
    for i in range(n):
        dx = poly[(i + 1) % n][0] - poly[i][0]
        dy = poly[(i + 1) % n][1] - poly[i][1]
        cls.append("H" if abs(dx) >= abs(dy) else "V")
    # group consecutive same-class edges (circular)
    start = 0
    while start < n and cls[start] == cls[start - 1]:
        start += 1
    if start == n:
        return None                       # all one class — degenerate
    runs = []
    i = start
    for _ in range(n):
        j = (start + _) % n
        if runs and cls[j] == runs[-1][0]:
            runs[-1][1].append(j)
        else:
            runs.append([cls[j], [j]])
    # each run -> its snap coordinate (median of member edge endpoints)
    lines = []
    for c, idxs in runs:
        pts = [poly[k] for k in idxs] + [poly[(idxs[-1] + 1) % n]]
        coord = float(np.median([p[1] for p in pts])) if c == "H" \
            else float(np.median([p[0] for p in pts]))
        lines.append((c, coord))
    # rebuild vertices at consecutive line intersections
    out = []
    m = len(lines)
    for k in range(m):
        c1, v1 = lines[k]
        c2, v2 = lines[(k + 1) % m]
        if c1 == c2:                      # merge same-orientation neighbours
            continue
        x = v2 if c2 == "V" else v1
        y = v1 if c1 == "H" else v2
        out.append((x, y))
    return out

BAND_PX = 11.0                            # measured stroke band after dilate
cnts, hier = cv2.findContours(heavy, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
rings = []
for i, c in enumerate(cnts):
    if hier[0][i][3] < 0 or cv2.contourArea(c) < 30000:
        continue
    eps = 0.004 * cv2.arcLength(c, True)
    poly = [tuple(p) for p in cv2.approxPolyDP(c, eps, True).reshape(-1, 2)]
    reg = manhattan(poly)
    if not reg or len(reg) < 4:
        continue
    # outward offset by half band width: shift every edge along its OUTWARD
    # normal (decided by an interior test at the edge midpoint), then
    # re-intersect consecutive H/V edges. Correct at notches, unlike any
    # centroid-side heuristic.
    regc = np.array(reg, np.float32)
    nreg = len(reg)
    shifted = []                        # (cls, coord) per edge, offset applied
    for k in range(nreg):
        ax, ay = reg[k]
        bx, by = reg[(k + 1) % nreg]
        horiz = abs(bx - ax) >= abs(by - ay)
        mx, my = (ax + bx) / 2, (ay + by) / 2
        if horiz:
            up = cv2.pointPolygonTest(regc, (float(mx), float(my - 3)), False) >= 0
            shifted.append(("H", ay + (BAND_PX / 2 if up else -BAND_PX / 2)))
        else:
            left = cv2.pointPolygonTest(regc, (float(mx - 3), float(my)), False) >= 0
            shifted.append(("V", ax + (BAND_PX / 2 if left else -BAND_PX / 2)))
    # bump collapse: a text blob on the border makes an in-and-back notch —
    # two same-class lines flanking one opposite line, at nearly the SAME
    # coordinate. Collapse the triple to one line. A genuine jog (the 3.014 m
    # step) CHANGES level and stays — it survives any tolerance below the
    # step size. Tol: 1.8 m in px.
    BUMP_TOL_PX = 1.8 / PT2M * SC        # triple collapse: same-level return
    RETURN_TOL_PX = 3.4 / PT2M * SC      # 5-line collapse: near-level return
    SHORT_LEN_PX = 9.0 / PT2M * SC       # ...if the interruption is short
    lines = list(shifted)
    changed = True
    while changed and len(lines) > 4:
        changed = False
        m = len(lines)
        # 5-line pattern: H(y0) V H(y1, SHORT) V H(y2~y0) -> H  (text bump;
        # a genuine jog's new level PERSISTS, so its middle run is long)
        for k in range(m):
            c = [lines[(k + j) % m] for j in range(5)]
            if (c[0][0] == c[2][0] == c[4][0] != c[1][0] and c[1][0] == c[3][0]
                    and abs(c[0][1] - c[4][1]) < RETURN_TOL_PX
                    and abs(c[3][1] - c[1][1]) < SHORT_LEN_PX):
                merged = (c[0][0], (c[0][1] + c[4][1]) / 2)
                idxs = sorted(((k + j) % m for j in range(5)), reverse=True)
                for ix in idxs:
                    lines.pop(ix)
                lines.insert(idxs[-1], merged)
                changed = True
                break
        if changed:
            continue
        m = len(lines)
        for k in range(m):
            c0, v0 = lines[k]
            c1, v1 = lines[(k + 1) % m]
            c2, v2 = lines[(k + 2) % m]
            if c0 == c2 and c0 != c1 and abs(v0 - v2) < BUMP_TOL_PX:
                merged = (c0, (v0 + v2) / 2)
                idxs = sorted(((k) % m, (k + 1) % m, (k + 2) % m), reverse=True)
                for ix in idxs:
                    lines.pop(ix)
                lines.insert(min(k, (k + 2) % m) if (k + 2) % m > k else 0, merged)
                changed = True
                break
    # adjacent same-class lines (left over after collapses) -> merge
    merged2 = []
    for c, v in lines:
        if merged2 and merged2[-1][0] == c:
            merged2[-1] = (c, (merged2[-1][1] + v) / 2)
        else:
            merged2.append((c, v))
    if len(merged2) > 1 and merged2[0][0] == merged2[-1][0]:
        merged2[0] = (merged2[0][0], (merged2[0][1] + merged2[-1][1]) / 2)
        merged2.pop()
    lines = merged2
    off = []
    m = len(lines)
    for k in range(m):
        c1, v1 = lines[k]
        c2, v2 = lines[(k + 1) % m]
        if c1 == c2:
            continue
        x = v2 if c2 == "V" else v1
        y = v1 if c1 == "H" else v2
        off.append((x, y))
    ring = [(float(px / SC * PT2M), float((h_pt - py / SC) * PT2M)) for px, py in off]
    a_m2 = abs(sum(ring[j][0] * ring[(j + 1) % len(ring)][1]
                   - ring[(j + 1) % len(ring)][0] * ring[j][1]
                   for j in range(len(ring)))) / 2.0
    rings.append({
        "area_m2": round(a_m2, 1),
        "n_vertices": len(ring),
        "ring": ring,
        "source_contour": i,
        "provenance": {
            "extractor": "subject_rings.py",
            "pdf": os.path.abspath(a.pdf),
            "page_zero_based": a.page,
            "dpi": DPI,
            "plot_scale": PLOT,
            "roi_fraction": [fx0, fy0, fx1, fy1],
            "close_kernel_px": a.close,
            "coordinate_frame": "local-page-derived-metres-east-north",
        },
    })
rings.sort(key=lambda r: -r["area_m2"])
for rank, r in enumerate(rings, 1):
    r["id"] = f"subject-ring-{rank:03d}"
    print(f"ring: {r['n_vertices']} vertices, {r['area_m2']} m2 (manhattan mid-band)")
json.dump(rings, open(a.out, "w"))
print("->", a.out)

