#!/usr/bin/env python3
"""Global printed-area → face assignment, versus face_check's greedy matcher.

Why this exists
---------------
run_482.py's live "straight lots" path uses raster_lots.py. On 482.pdf that
front-end yields 21 faces but only 3 above the 2000 pt^2 cutoff, and those
three are merged blobs — so the 2/3 validated / 9.08% scale-spread result is
a *face-detection* failure, not a VLM or matcher failure. plat2json.py
--page 1 --bridge-gaps 0.5 plus face_check already produces lot-scale faces
(17/18 printed areas matched). This script keeps that geometry and replaces
greedy 1:1 area matching with a global min-cost (Hungarian) assignment.

It does not touch prompts. Area Thirty3 printed-areas / lots goldens are
held-out oracles: used here only to *score* an algorithm, not to tune one.

Usage
-----
    python assoc_assign.py PLAN.json PRINTED.json
        [--fabric-geojson faces.geojson]   # identity truth (optional)
        [--area-tol 0.08] [--min-area 25] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

import cogo_assemble as CA
import face_check as FC
import raster_lots as RL


BIG = 1e6


def extract_faces(plan_path, tol=0.25, min_area=25.0, stitch=True):
    plan = json.load(open(plan_path))
    segs = [tuple(L[:4]) for L in plan.get("lines", [])
            if math.hypot(L[2] - L[0], L[3] - L[1]) > 1e-9]
    if not segs:
        sys.exit("plan has no lines")
    nodes, edges = CA.planarize(segs, tol=tol)
    seen, uniq = set(), []
    for e in edges:
        key = (min(e["a"], e["b"]), max(e["a"], e["b"]))
        if e["a"] == e["b"] or key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    edges = uniq
    n_joins = n_welds = 0
    if stitch:
        nodes, edges, n_joins, n_welds = FC.stitch_graph(nodes, edges)
    raw = CA.extract_faces(nodes, edges)
    faces = []
    for i, f in enumerate(raw):
        a = float(RL.face_area(f, nodes, edges))
        if a >= min_area:
            faces.append({"index": i, "area": a, "cycle": f})
    return faces, dict(n_segs=len(segs), n_edges=len(edges),
                       n_joins=n_joins, n_welds=n_welds, n_raw=len(raw))


def load_parcels(path):
    parcels = json.load(open(path))["parcels"]
    return [(p["id"], float(p.get("sqft", p.get("area", 0)))) for p in parcels]


def ransac_scale(faces, parcels, area_tol):
    """Same RANSAC-over-pairwise-ratios as face_check, scored with greedy matches."""
    areas = [f["area"] for f in faces]
    best = None
    for fa0 in areas:
        for _, pv0 in parcels:
            r = pv0 / fa0
            matches = greedy_match(areas, parcels, r, area_tol)
            err = sum(m["rel_err"] for m in matches)
            score = (len(matches), -err)
            if best is None or score > best[0]:
                best = (score, r, matches)
    return best[1], best[2]


def greedy_match(areas, parcels, scale, area_tol):
    used, matches = set(), []
    for fi, fa in enumerate(areas):
        cand = []
        for i, (pid, pv) in enumerate(parcels):
            if i in used:
                continue
            e = abs(fa * scale - pv) / pv
            if e <= area_tol:
                cand.append((e, i, pid, pv))
        if cand:
            e, i, pid, pv = min(cand)
            used.add(i)
            matches.append({"face": fi, "id": pid, "printed": pv,
                            "face_sqft": fa * scale, "rel_err": e})
    return matches


def hungarian_match(areas, parcels, scale, area_tol):
    n_f, n_p = len(areas), len(parcels)
    cost = np.full((n_f, n_p), BIG)
    for i, fa in enumerate(areas):
        for j, (_, pv) in enumerate(parcels):
            e = abs(fa * scale - pv) / pv
            if e <= area_tol:
                cost[i, j] = e
    ri, cj = linear_sum_assignment(cost)
    matches = []
    for i, j in zip(ri, cj):
        if cost[i, j] >= BIG / 2:
            continue
        pid, pv = parcels[j]
        matches.append({"face": int(i), "id": pid, "printed": pv,
                        "face_sqft": areas[i] * scale, "rel_err": float(cost[i, j])})
    return matches


def lock_unique_then_hungarian(areas, parcels, scale, area_tol):
    """Assign uniquely-printed parcels to their uniquely-best face, then Hungarian the rest."""
    counts = Counter(pv for _, pv in parcels)
    taken_f, taken_p = set(), set()
    locked = []
    for j, (pid, pv) in enumerate(parcels):
        if counts[pv] != 1:
            continue
        cand = [(abs(fa * scale - pv) / pv, i) for i, fa in enumerate(areas)
                if abs(fa * scale - pv) / pv <= area_tol]
        if len(cand) == 1:
            e, i = cand[0]
            taken_f.add(i)
            taken_p.add(j)
            locked.append({"face": i, "id": pid, "printed": pv,
                           "face_sqft": areas[i] * scale, "rel_err": e,
                           "locked": True})
    rest_f = [i for i in range(len(areas)) if i not in taken_f]
    rest_p = [j for j in range(len(parcels)) if j not in taken_p]
    if rest_f and rest_p:
        sub = hungarian_match([areas[i] for i in rest_f],
                              [parcels[j] for j in rest_p],
                              scale, area_tol)
        for m in sub:
            m["face"] = rest_f[m["face"]]
            m["locked"] = False
            locked.append(m)
    return locked


def scale_spread(matches, areas, scale):
    """Spread of implied sqft-per-unit^2 among matches: (max/min - 1)*100."""
    ratios = []
    for m in matches:
        fa = areas[m["face"]]
        if fa > 0 and m["printed"]:
            ratios.append(m["printed"] / fa)
    if len(ratios) < 2 or min(ratios) <= 0:
        return None
    return (max(ratios) / min(ratios) - 1) * 100


def identity_score(matches, fabric_by_face, unique_printed):
    """Compare assignment labels to fabric_compare identity on the same face index."""
    hits = {"all": [0, 0], "unique": [0, 0], "class": [0, 0]}
    detail = []
    for m in matches:
        truth = fabric_by_face.get(m["face"])
        if not truth:
            detail.append({**m, "fabric": None, "ok": None})
            continue
        ok = (m["id"] == truth)
        bucket = "unique" if m["printed"] in unique_printed else "class"
        hits[bucket][1] += 1
        hits["all"][1] += 1
        if ok:
            hits[bucket][0] += 1
            hits["all"][0] += 1
        detail.append({**m, "fabric": truth, "ok": ok})
    return hits, detail


def summarize(name, matches, parcels, areas, scale, fabric_by_face):
    n_p = len(parcels)
    matched_ids = {m["id"] for m in matches}
    missing = [pid for pid, _ in parcels if pid not in matched_ids]
    counts = Counter(pv for _, pv in parcels)
    unique_printed = {pv for pv, c in counts.items() if c == 1}
    out = {
        "method": name,
        "n_matched": len(matches),
        "n_parcels": n_p,
        "missing": missing,
        "scale": scale,
        "scale_spread_pct": scale_spread(matches, areas, scale),
        "mean_rel_err": (sum(m["rel_err"] for m in matches) / len(matches)) if matches else None,
        "max_rel_err": max((m["rel_err"] for m in matches), default=None),
    }
    if fabric_by_face:
        hits, detail = identity_score(matches, fabric_by_face, unique_printed)
        out["identity"] = {k: {"correct": a, "scored": b,
                               "acc": (a / b if b else None)} for k, (a, b) in hits.items()}
        out["pairs"] = detail
    else:
        out["pairs"] = matches
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan")
    ap.add_argument("printed")
    ap.add_argument("--fabric-geojson", default=None,
                    help="fabric_compare faces GeoJSON used only as identity truth")
    ap.add_argument("--area-tol", type=float, default=0.08)
    ap.add_argument("--min-area", type=float, default=25.0)
    ap.add_argument("--tol", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    faces, meta = extract_faces(a.plan, tol=a.tol, min_area=a.min_area)
    areas = [f["area"] for f in faces]
    parcels = load_parcels(a.printed)
    scale, _ = ransac_scale(faces, parcels, a.area_tol)

    fabric_by_face = {}
    if a.fabric_geojson:
        gj = json.load(open(a.fabric_geojson))
        for feat in gj.get("features", []):
            props = feat.get("properties") or {}
            if props.get("lot"):
                fabric_by_face[int(props["face"])] = props["lot"]

    methods = {
        "greedy": greedy_match(areas, parcels, scale, a.area_tol),
        "hungarian": hungarian_match(areas, parcels, scale, a.area_tol),
        "lock_unique+hungarian": lock_unique_then_hungarian(areas, parcels, scale, a.area_tol),
    }

    print(f"[{a.plan.rsplit('/', 1)[-1]}] {meta['n_segs']} segs -> {len(faces)} faces "
          f">= {a.min_area:g} ({meta['n_raw']} raw, {meta['n_joins']} joins, {meta['n_welds']} welds)")
    print(f"  scale {scale:.2f} sqft/unit^2  (RANSAC, same as face_check)")
    print(f"  parcels {len(parcels)}  faces {len(faces)}  fabric identities {len(fabric_by_face)}")

    report = {"plan": a.plan, "printed": a.printed, "scale": scale,
              "n_faces": len(faces), "meta": meta, "methods": {}}
    for name, matches in methods.items():
        s = summarize(name, matches, parcels, areas, scale, fabric_by_face)
        report["methods"][name] = s
        ident = s.get("identity") or {}
        acc = ident.get("all", {})
        u = ident.get("unique", {})
        c = ident.get("class", {})
        ident_s = ""
        if acc:
            ident_s = (f"  identity all {acc['correct']}/{acc['scored']}"
                       f"  unique {u['correct']}/{u['scored']}"
                       f"  equal-area class {c['correct']}/{c['scored']}")
        print(f"  {name:24}  {s['n_matched']}/{s['n_parcels']} area-matched  "
              f"spread {s['scale_spread_pct']:.2f}%  "
              f"mean err {100*s['mean_rel_err']:.2f}%  missing {s['missing']}{ident_s}")

    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
