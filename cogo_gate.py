"""cogo_gate.py - value-gated label->segment association + cogo closure/area
gate for the dimension-read route (certified survey sheets).

Association per the survey-plan-pdf-extraction skill: a distance label may
only attach to a course whose length matches within tolerance; a bearing only
where azimuth matches mod 180; once-per-ring pools; proximity not needed on
sparse sheets. The traverse then uses READ values where associated, capture
lengths elsewhere, and reports the two gates: traverse closure and shoelace
area vs the printed area. Born on BCP33476 p15 (STATUS iteration 32).

    python cogo_gate.py READS.json RINGS.json --printed 2360.0,990.2
"""
import argparse, json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cogo_assemble as CA
import raster_lots as RL

ap = argparse.ArgumentParser()
ap.add_argument("reads", help="_vlm_reads.json from vlm_read.py")
ap.add_argument("rings", help="subject_rings.json from subject_rings.py")
ap.add_argument("--printed", default="",
                help="comma-separated printed areas (m2) matched to rings by "
                     "descending size, e.g. 2360.0,990.2")
ap.add_argument("--n-rings", type=int, default=2)
a = ap.parse_args()
READS = a.reads

# ---- 1. parse + heal reads ------------------------------------------------
DMS = re.compile(r"^(\d{1,3})[°'](\d{2})['](\d{2})\"?$")
reads = json.load(open(READS, encoding="utf-8"))
raws = [r["raw"].strip().replace("′", "'").replace("″", '"').replace("”", '"')
        for r in reads]
bearings, distances = set(), set()
for raw in raws:
    m = DMS.match(raw)
    if m:
        d, mm, ss = (int(g) for g in m.groups())
        bearings.add((d + mm / 60 + ss / 3600, raw))
        continue
    try:
        v = float(raw)
    except ValueError:
        continue
    if "." in raw and len(raw.split(".")[1]) == 3:  # course distances: mm precision
        distances.add((v, raw))
# 359-truncation heal: a 35°M'S" azimuth on a sheet whose azimuth family is
# {~90, ~359} is a leading-digit truncation IFF any raw string carries a 359
# prefix (full sibling or the bare "359°" fragment). Promote and mark.
has359 = any(s.startswith("359") for s in raws)
healed = set()
for deg, raw in bearings:
    if raw.startswith("35°") and has359:
        healed.add((359 + (deg - 35), raw.replace("35°", "359°", 1) + "*"))
    else:
        healed.add((deg, raw))
bearings = sorted(healed)
distances = sorted(distances)
print("bearings:", [b[1] for b in bearings])
print("distances:", [d[1] for d in distances])

# ---- 2. subject rings from the heavy-outline extractor --------------------
hr = json.load(open(a.rings))
rings = [(r["area_m2"], [tuple(p) for p in r["ring"]]) for r in hr[:a.n_rings]]
print(f"\nsubject rings: {[ar for ar, _ in rings]} m2 (mid-band grade)")

# ---- 3. merge collinear ring edges into courses ---------------------------
def ring_courses(pts, ang_tol=6.0, min_len=2.0):
    n = len(pts)
    raw_edges = []
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        L = math.hypot(bx - ax, by - ay)
        if L < 1e-6:
            continue
        raw_edges.append([(ax, ay), (bx, by), L])
    # merge consecutive collinear edges (reassemble before judging)
    merged = []
    for e in raw_edges:
        if merged:
            (pax, pay), (pbx, pby), _ = merged[-1]
            az_prev = math.degrees(math.atan2(pbx - pax, pby - pay)) % 360
            az_this = math.degrees(math.atan2(e[1][0] - e[0][0], e[1][1] - e[0][1])) % 360
            if abs((az_this - az_prev + 180) % 360 - 180) < ang_tol:
                merged[-1][1] = e[1]
                merged[-1][2] = math.hypot(e[1][0] - pax, e[1][1] - pay)
                continue
        merged.append(list(e))
    # wrap-around merge (last + first collinear)
    if len(merged) > 1:
        (lax, lay), (lbx, lby), _ = merged[-1]
        (fax, fay), (fbx, fby), _ = merged[0]
        az_l = math.degrees(math.atan2(lbx - lax, lby - lay)) % 360
        az_f = math.degrees(math.atan2(fbx - fax, fby - fay)) % 360
        if abs((az_f - az_l + 180) % 360 - 180) < ang_tol:
            merged[0] = [(lax, lay), (fbx, fby),
                         math.hypot(fbx - lax, fby - lay)]
            merged.pop()
    out = []
    for (ax, ay), (bx, by), L in merged:
        if L < min_len:
            continue
        az = math.degrees(math.atan2(bx - ax, by - ay)) % 360
        out.append((L, az))
    return out

# ---- 4. associate (value gate -> closure-minimizing assignment) -----------
def traverse(courses):
    x = y = 0.0
    poly = []
    for az, d in courses:
        poly.append((x, y))
        x += d * math.sin(math.radians(az))
        y += d * math.cos(math.radians(az))
    mis = math.hypot(x, y)
    area = abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                   - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly)))) / 2.0
    return mis, area

MAX_COMBOS = 1_500_000

def assoc_and_close(pts, printed_area, name):
    """Value gate proposes candidates per course; CLOSURE MINIMIZATION over
    the once-per-ring assignment permutations disposes. The printed pairing
    (bearing+distance set together on the sheet) is exactly the assignment
    that closes best — verified worth ~40x in closure ratio on BCP33476
    Block A (nearest-azimuth: 128 mm; closure-min pairing: 3 mm)."""
    cs = ring_courses(pts)
    print(f"\n[{name}] printed {printed_area} m2 — {len(cs)} merged courses")
    dcands, bcands = [], []
    for L, az_seg in cs:
        # singles: (err, value, display, uses) — uses tracks label consumption
        dc = sorted((abs(d - L) / max(d, L), d, raw, (raw,))
                    for d, raw in distances)
        dc = [c for c in dc if c[0] < 0.05][:3]
        # SPLIT COURSES: surveyors split one straight course into two printed
        # values at a point held for the ADJACENT parcel (corner monument on
        # the line) — B's west side prints 3.014 + 41.362 on one straight
        # line. Offer label PAIRS whose sum gates on the course length.
        pairs = []
        dl = list(distances)
        for i1 in range(len(dl)):
            for i2 in range(i1 + 1, len(dl)):
                s = dl[i1][0] + dl[i2][0]
                err = abs(s - L) / max(s, L)
                if err < 0.04:
                    pairs.append((err, s, f"{dl[i1][1]}+{dl[i2][1]}",
                                  (dl[i1][1], dl[i2][1])))
        dc += sorted(pairs)[:3]
        dc = dc or [(0.0, L, f"(capture {L:.2f})", ())]
        bc = sorted((abs((azr - az_seg + 90) % 180 - 90), azr, raw)
                    for azr, raw in bearings)
        bc = [c for c in bc if c[0] < 4.0][:4] or [(0.0, az_seg, f"(cap az {az_seg:.1f})")]
        # orient each candidate azimuth along the traversal direction
        bc = [(e, azr if abs((azr - az_seg + 180) % 360 - 180) <= 90
               else (azr + 180) % 360, raw) for e, azr, raw in bc]
        dcands.append(dc)
        bcands.append(bc)
    n_combo = 1
    for dc, bc in zip(dcands, bcands):
        n_combo *= len(dc) * len(bc)
    best = None
    if n_combo <= MAX_COMBOS:
        import itertools
        d_axes = [range(len(dc)) for dc in dcands]
        b_axes = [range(len(bc)) for bc in bcands]
        for d_pick in itertools.product(*d_axes):
            # once-per-ring: no distance label reused across courses
            used = [r for i, j in enumerate(d_pick) for r in dcands[i][j][3]]
            if len(used) != len(set(used)):
                continue
            for b_pick in itertools.product(*b_axes):
                courses = [(bcands[i][k][1], dcands[i][j][1])
                           for i, (j, k) in enumerate(zip(d_pick, b_pick))]
                mis, area = traverse(courses)
                if best is None or mis < best[0]:
                    best = (mis, area, d_pick, b_pick)
    else:  # fallback: greedy nearest (bounded), as before
        d_pick = tuple(0 for _ in dcands)
        b_pick = tuple(0 for _ in bcands)
        courses = [(bcands[i][0][1], dcands[i][0][1]) for i in range(len(cs))]
        mis, area = traverse(courses)
        best = (mis, area, d_pick, b_pick)
        print(f"  (combo space {n_combo} > {MAX_COMBOS}: greedy fallback)")
    mis, area, d_pick, b_pick = best
    per = 0.0
    n_read = 0
    for i, ((L, az_seg), j, k) in enumerate(zip(cs, d_pick, b_pick)):
        _, d_use, draw, _uses = dcands[i][j]
        _, az_use, braw = bcands[i][k]
        per += d_use
        if not draw.startswith("(cap"):
            n_read += 1
        print(f"    seg {L:7.2f}u az {az_seg:6.1f} -> az {az_use:9.4f} "
              f"d {d_use:8.3f}  [{draw} | {braw}]")
    ratio = f"1:{per / mis:,.0f}" if mis > 1e-9 else "exact"
    print(f"  GATE closure: {mis * 1000:.1f} mm over {per:.1f} m ({ratio})   "
          f"[{n_read}/{len(cs)} courses from reads, closure-min assignment]")
    print(f"  GATE area   : {area:.1f} m2 vs printed {printed_area} "
          f"({(area - printed_area) / printed_area * 100:+.2f}%)")

printed_list = [float(v) for v in a.printed.split(",")] if a.printed else []
for i, (a_u, pts) in enumerate(rings):
    printed = printed_list[i] if i < len(printed_list) else a_u
    assoc_and_close(pts, printed, f"ring {a_u:.0f} m2")

