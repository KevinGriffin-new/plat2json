#!/usr/bin/env python3
"""Key-free comparison of flags-off (baseline) vs opt-in recipe geometry.

Used as a library, a wrapper around two existing plan-JSON files, or as
`python compare_recipe.py <pdf> <out.json>` which runs plat2json twice
(baseline, then the opt-in recipe) and writes the chosen primary geometry (baseline by default; recipe when a
key-free self-check is confident) plus a `report` block. Default
plat2json (no --compare-recipe) geometry output is unchanged.

Disagreement thresholds were calibrated on the NCDOT/Adams dev keys only
(see plan.md); they are not derived from 482 or other frozen sheets.

    python compare_recipe.py --off baseline.json --on recipe.json
    python compare_recipe.py sheet.pdf out.json --page 3
    python -m compare_recipe --off a.json --on b.json --write-out combined.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import selfcheck

# ---------------------------------------------------------------------------
# Calibrated thresholds (NCDOT + Adams dev; not 482 / frozen).
# A sheet is flagged when any of these fire. Values are filled after the
# sweep in _calibrate; the defaults below are the chosen operating point.
# ---------------------------------------------------------------------------
DEFAULT_MATCH_TOL_M = 0.50  # "a few px" at typical plat scale (~0.3–0.8 m)
# Fraction of one side's sampled length that must lie within MATCH_TOL_M
# of the other. Below this, the sides disagree.
DEFAULT_MIN_COVERAGE = 0.97
# Bounding-box area of all endpoints, recipe / baseline. Extra-panel
# expansions show up here even when added ink is short.
DEFAULT_MAX_BBOX_AREA_RATIO = 1.10
DEFAULT_MIN_BBOX_AREA_RATIO = 0.90
# Absolute segment-count relative change (max/min - 1).
DEFAULT_MAX_SEG_REL_DELTA = 0.08
# Added polyline-length relative to baseline length.
DEFAULT_MAX_ABS_LENGTH_RATIO = 0.08

REASON_DISAGREE = "recipe_baseline_disagree"
PRIMARY_BASELINE = "baseline"
PRIMARY_RECIPE = "recipe"

# Opt-in recipe flags (must match the documented recipe; not a per-sheet knob).
RECIPE_ARGV = [
    "--cluster-crop",
    "--cluster-expand", "6",
    "--core-halo",
    "--long-t",
]


def _segments(geo):
    """Yield (x0, y0, x1, y1) from a plat2json plan-JSON (the `lines` array)."""
    if not geo:
        return
    for row in geo.get("lines") or []:
        if len(row) >= 4:
            yield float(row[0]), float(row[1]), float(row[2]), float(row[3])


def _seg_length(seg):
    x0, y0, x1, y1 = seg
    return math.hypot(x1 - x0, y1 - y0)


def total_length(geo):
    return sum(_seg_length(s) for s in _segments(geo))


def segment_count(geo):
    return sum(1 for _ in _segments(geo))


def endpoint_bbox(geo):
    xs, ys = [], []
    for x0, y0, x1, y1 in _segments(geo):
        xs.extend((x0, x1))
        ys.extend((y0, y1))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bbox_area(bbox):
    if not bbox:
        return 0.0
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_wh(bbox):
    if not bbox:
        return 0.0, 0.0
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0), max(0.0, y1 - y0)


def _sample_points(geo, step):
    """Sample points along each segment, spaced about `step` apart.

    Endpoints are always included so short segments still vote. Returns
    (points Nx2 list, weights per point = adjacent half-lengths).
    """
    pts = []
    wts = []
    for x0, y0, x1, y1 in _segments(geo):
        length = math.hypot(x1 - x0, y1 - y0)
        if length < 1e-9:
            pts.append((x0, y0))
            wts.append(0.0)
            continue
        n = max(1, int(math.ceil(length / step)))
        for i in range(n + 1):
            t = i / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
            # endpoint samples share the segment; interior samples get step.
            if i == 0 or i == n:
                wts.append(length / (2 * n) if n else length)
            else:
                wts.append(length / n)
    return pts, wts


def _coverage(src_geo, ref_geo, tol, step):
    """Weighted fraction of `src` length that lies within `tol` of `ref`."""
    src_pts, src_w = _sample_points(src_geo, step)
    ref_pts, _ = _sample_points(ref_geo, step)
    if not src_pts:
        return 1.0 if not ref_pts else 0.0
    if not ref_pts:
        return 0.0
    try:
        import numpy as np
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(ref_pts, dtype=float))
        dist, _ = tree.query(np.asarray(src_pts, dtype=float), k=1, workers=-1)
        w = np.asarray(src_w, dtype=float)
        total = float(w.sum())
        if total <= 0:
            return float((dist <= tol).mean())
        return float(w[dist <= tol].sum() / total)
    except ImportError:
        # Pure-Python fallback (tests / tiny inputs).
        hit = 0.0
        tot = 0.0
        for (x, y), w in zip(src_pts, src_w):
            d2min = min((x - rx) ** 2 + (y - ry) ** 2 for rx, ry in ref_pts)
            tot += w
            if d2min <= tol * tol:
                hit += w
        return hit / tot if tot else 1.0


def closed_polyline_faces(geo, close_tol=0.05):
    """Closed polylines as crude faces: (centroid, area, length).

    plat2json's `polylines` are ordered traces; a ring with start≈end is a
    face candidate. This is key-free and cheap, not a full planarization.
    """
    faces = []
    for poly in geo.get("polylines") or []:
        # Trailing layer name (e.g. "PROPERTY_LINE") is not a vertex.
        pts = [pt for pt in (poly or [])
               if isinstance(pt, (list, tuple)) and len(pt) >= 2
               and isinstance(pt[0], (int, float))
               and isinstance(pt[1], (int, float))]
        if len(pts) < 4:
            continue
        x0, y0 = float(pts[0][0]), float(pts[0][1])
        x1, y1 = float(pts[-1][0]), float(pts[-1][1])
        if math.hypot(x1 - x0, y1 - y0) > close_tol:
            continue
        # shoelace
        area = 0.0
        cx = cy = 0.0
        n = len(pts)
        for i in range(n - 1):
            xa, ya = float(pts[i][0]), float(pts[i][1])
            xb, yb = float(pts[i + 1][0]), float(pts[i + 1][1])
            cross = xa * yb - xb * ya
            area += cross
            cx += (xa + xb) * cross
            cy += (ya + yb) * cross
        area *= 0.5
        if abs(area) < 1e-6:
            continue
        cx /= (6.0 * area)
        cy /= (6.0 * area)
        faces.append({"cx": cx, "cy": cy, "area": abs(area)})
    return faces


def match_faces(faces_a, faces_b, pos_tol=2.0, area_frac=0.15):
    """Greedy match of closed-polyline faces by centroid + area.

    Returns (n_matched, only_a, only_b).
    """
    unused = set(range(len(faces_b)))
    matched = 0
    only_a = 0
    for fa in faces_a:
        best, best_i = None, None
        for i in unused:
            fb = faces_b[i]
            if math.hypot(fa["cx"] - fb["cx"], fa["cy"] - fb["cy"]) > pos_tol:
                continue
            denom = max(fa["area"], fb["area"], 1e-9)
            if abs(fa["area"] - fb["area"]) / denom > area_frac:
                continue
            d = abs(fa["area"] - fb["area"]) / denom
            if best is None or d < best:
                best, best_i = d, i
        if best_i is None:
            only_a += 1
        else:
            unused.remove(best_i)
            matched += 1
    return matched, only_a, len(unused)


def compare_geometries(baseline, recipe, tol=DEFAULT_MATCH_TOL_M, sample_step=None):
    """Return a metrics dict comparing two plat2json plan-JSON objects."""
    if sample_step is None:
        sample_step = max(0.25, tol / 2.0)
    n_base = segment_count(baseline)
    n_rec = segment_count(recipe)
    len_base = total_length(baseline)
    len_rec = total_length(recipe)
    bb_base = endpoint_bbox(baseline)
    bb_rec = endpoint_bbox(recipe)
    area_base = bbox_area(bb_base)
    area_rec = bbox_area(bb_rec)
    w_base, h_base = bbox_wh(bb_base)
    w_rec, h_rec = bbox_wh(bb_rec)

    both_empty = (n_base == 0 and n_rec == 0)
    if both_empty:
        rec_cov = 1.0
        base_cov = 1.0
    else:
        rec_cov = _coverage(recipe, baseline, tol, sample_step)
        base_cov = _coverage(baseline, recipe, tol, sample_step)

    faces_b = closed_polyline_faces(baseline)
    faces_r = closed_polyline_faces(recipe)
    n_face_match, faces_only_base, faces_only_rec = match_faces(faces_b, faces_r)

    length_ratio = (len_rec / len_base) if len_base > 1e-9 else (1.0 if len_rec < 1e-9 else float("inf"))
    added_length_ratio = (len_rec - len_base) / len_base if len_base > 1e-9 else (0.0 if len_rec < 1e-9 else float("inf"))
    bbox_area_ratio = (area_rec / area_base) if area_base > 1e-9 else (1.0 if area_rec < 1e-9 else float("inf"))
    if n_base == 0 and n_rec == 0:
        seg_rel = 0.0
    else:
        seg_rel = abs(n_rec - n_base) / max(n_base, n_rec, 1)

    return {
        "n_segments_baseline": n_base,
        "n_segments_recipe": n_rec,
        "n_polylines_baseline": len((baseline or {}).get("polylines") or []),
        "n_polylines_recipe": len((recipe or {}).get("polylines") or []),
        "length_baseline": round(len_base, 4),
        "length_recipe": round(len_rec, 4),
        "length_ratio": None if math.isinf(length_ratio) else round(length_ratio, 4),
        "added_length_ratio": None if math.isinf(added_length_ratio) else round(added_length_ratio, 4),
        "bbox_baseline": None if bb_base is None else [round(v, 3) for v in bb_base],
        "bbox_recipe": None if bb_rec is None else [round(v, 3) for v in bb_rec],
        "bbox_wh_baseline": [round(w_base, 3), round(h_base, 3)],
        "bbox_wh_recipe": [round(w_rec, 3), round(h_rec, 3)],
        "bbox_area_ratio": None if math.isinf(bbox_area_ratio) else round(bbox_area_ratio, 4),
        "seg_rel_delta": round(seg_rel, 4),
        "match_tol_m": tol,
        "recipe_covered_by_baseline": round(rec_cov, 4),
        "baseline_covered_by_recipe": round(base_cov, 4),
        "n_closed_faces_baseline": len(faces_b),
        "n_closed_faces_recipe": len(faces_r),
        "n_closed_faces_matched": n_face_match,
        "faces_only_in_baseline": faces_only_base,
        "faces_only_in_recipe": faces_only_rec,
        "both_empty": both_empty,
    }


def disagree_reasons(metrics, thresholds=None):
    """List of threshold names that fired. Empty => agreement."""
    t = dict(
        min_coverage=DEFAULT_MIN_COVERAGE,
        max_bbox_area_ratio=DEFAULT_MAX_BBOX_AREA_RATIO,
        min_bbox_area_ratio=DEFAULT_MIN_BBOX_AREA_RATIO,
        max_seg_rel_delta=DEFAULT_MAX_SEG_REL_DELTA,
        max_abs_length_ratio=DEFAULT_MAX_ABS_LENGTH_RATIO,
    )
    if thresholds:
        t.update(thresholds)
    if metrics.get("both_empty"):
        return []
    reasons = []
    rec_cov = metrics["recipe_covered_by_baseline"]
    base_cov = metrics["baseline_covered_by_recipe"]
    if rec_cov < t["min_coverage"]:
        reasons.append("recipe_not_covered_by_baseline")
    if base_cov < t["min_coverage"]:
        reasons.append("baseline_not_covered_by_recipe")
    bar = metrics.get("bbox_area_ratio")
    if bar is None:
        reasons.append("bbox_incomparable")
    else:
        if bar > t["max_bbox_area_ratio"]:
            reasons.append("bbox_area_expanded")
        if bar < t["min_bbox_area_ratio"]:
            reasons.append("bbox_area_shrunk")
    if metrics["seg_rel_delta"] > t["max_seg_rel_delta"]:
        reasons.append("segment_count_delta")
    alr = metrics.get("added_length_ratio")
    if alr is None or abs(alr) > t["max_abs_length_ratio"]:
        reasons.append("length_delta")
    if metrics["faces_only_in_baseline"] or metrics["faces_only_in_recipe"]:
        reasons.append("closed_face_set_differs")
    return reasons


def choose_primary(metrics, reasons, features=None):
    """Pick published geometry via the key-free self-check.

    When the traces agree, primary stays baseline (they are the same).
    When they disagree, selfcheck.decide_primary may select recipe or
    baseline with needs_human=False, or keep baseline and flag. Features
    come from added-linework connectivity, matchline side-of-ink, title
    text, and closure; no sheet keys or printed-area keys are used.
    """
    primary, needs_human, why, conf = selfcheck.decide_primary(
        features, disagreed=bool(reasons)
    )
    return primary, needs_human, why, conf


def build_report(baseline, recipe, thresholds=None, tol=DEFAULT_MATCH_TOL_M,
                 pdf_path=None, page=None, plot_scale=250.0, words=None):
    metrics = compare_geometries(baseline, recipe, tol=tol)
    reasons = disagree_reasons(metrics, thresholds)
    features = selfcheck.selfcheck_features(
        baseline, recipe, pdf_path=pdf_path, page=page,
        plot_scale=plot_scale, tol=tol, words=words,
    )
    primary, needs_human, why, conf = choose_primary(metrics, reasons, features)
    report = {
        "needs_human": needs_human,
        "reason": REASON_DISAGREE if needs_human else None,
        "disagree_reasons": reasons,
        "primary": primary,
        "metrics": metrics,
        "selfcheck": {
            "decision": primary,
            "needs_human": needs_human,
            "confidence": conf,
            "why": why,
            "features": features,
        },
    }
    return report


def apply_report_to_output(baseline_geo, recipe_geo, report):
    """Copy the primary geometry and attach `report`. Never invents linework."""
    primary = report.get("primary") or PRIMARY_BASELINE
    src = recipe_geo if primary == PRIMARY_RECIPE else baseline_geo
    out = json.loads(json.dumps(src))  # deep copy via JSON (plan-JSON is plain)
    out["report"] = report
    return out


def load_geo(path):
    with open(path) as f:
        return json.load(f)


def _run_plat2json(plat2json, pdf, out_path, extra, page=None, dpi=None, cwd=None):
    cmd = [sys.executable, plat2json, pdf, out_path]
    if page is not None:
        cmd += ["--page", str(page)]
    if dpi is not None:
        cmd += ["--dpi", str(dpi)]
    cmd += list(extra)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc


def run_pair_on_pdf(pdf, out_path, plat2json=None, page=None, dpi=None,
                    workdir=None, recipe_argv=None):
    """Run baseline and recipe, write combined JSON to `out_path`."""
    plat2json = plat2json or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "plat2json.py")
    recipe_argv = list(recipe_argv if recipe_argv is not None else RECIPE_ARGV)
    workdir = workdir or os.getcwd()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="compare_recipe_") as tmp:
        off_path = os.path.join(tmp, "baseline.json")
        on_path = os.path.join(tmp, "recipe.json")
        off = _run_plat2json(plat2json, pdf, off_path, [], page=page, dpi=dpi, cwd=workdir)
        if off.returncode != 0:
            raise RuntimeError(
                f"baseline plat2json failed (rc={off.returncode}):\n{off.stderr[-4000:]}"
            )
        on = _run_plat2json(plat2json, pdf, on_path, recipe_argv, page=page, dpi=dpi, cwd=workdir)
        if on.returncode != 0:
            raise RuntimeError(
                f"recipe plat2json failed (rc={on.returncode}):\n{on.stderr[-4000:]}"
            )
        baseline = load_geo(off_path)
        recipe = load_geo(on_path)
        report = build_report(baseline, recipe, pdf_path=pdf, page=page)
        # Keep the plat2json console fragments for diagnosis, not for scoring.
        report["baseline_log_tail"] = (off.stderr or "")[-2000:]
        report["recipe_log_tail"] = (on.stderr or "")[-2000:]
        combined = apply_report_to_output(baseline, recipe, report)
        with open(out_path, "w") as f:
            json.dump(combined, f, indent=2)
            f.write("\n")
        return report


def _cli(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare baseline vs opt-in recipe geometry (key-free).")
    ap.add_argument("pdf", nargs="?", help="input plat PDF (runs plat2json twice)")
    ap.add_argument("out", nargs="?", help="combined output JSON (baseline + report)")
    ap.add_argument("--off", help="existing baseline plan-JSON")
    ap.add_argument("--on", help="existing recipe plan-JSON")
    ap.add_argument("--write-out", help="write combined JSON (with --off/--on)")
    ap.add_argument("--page", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=None)
    ap.add_argument("--plat2json", default=None, help="path to plat2json.py")
    ap.add_argument("--tol", type=float, default=DEFAULT_MATCH_TOL_M,
                    help="match tolerance in plan metres (default 0.50)")
    ap.add_argument("--plot-scale", type=float, default=250.0,
                    help="plot scale denominator, used to map PDF text to plan metres")
    ap.add_argument("--pdf-for-text", default=None,
                    help="PDF to read text from when comparing two existing JSONs")
    args = ap.parse_args(argv)

    if args.off and args.on:
        baseline = load_geo(args.off)
        recipe = load_geo(args.on)
        pdf_for_text = args.pdf_for_text or args.pdf
        report = build_report(
            baseline, recipe, tol=args.tol,
            pdf_path=pdf_for_text, page=args.page,
            plot_scale=args.plot_scale,
        )
        if args.write_out:
            combined = apply_report_to_output(baseline, recipe, report)
            os.makedirs(os.path.dirname(os.path.abspath(args.write_out)) or ".", exist_ok=True)
            with open(args.write_out, "w") as f:
                json.dump(combined, f, indent=2)
                f.write("\n")
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0 if not report["needs_human"] else 2

    if not args.pdf or not args.out:
        ap.error("provide either --off and --on, or a PDF and an output path")
    report = run_pair_on_pdf(
        args.pdf, args.out,
        plat2json=args.plat2json, page=args.page, dpi=args.dpi,
    )
    json.dump({k: report[k] for k in ("needs_human", "reason", "disagree_reasons",
                                      "primary", "metrics", "selfcheck")},
              sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if not report["needs_human"] else 2


if __name__ == "__main__":
    sys.exit(_cli())
