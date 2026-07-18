"""Fit gated survey rings to a current parcel fabric at fixed metric scale.

Unlike fabric_compare.py's face-to-parcel matcher, this module permits one
survey ring to cover a union of successor parcels. It never varies scale or
mirror state. Rotation is constrained by a document prior and a runner-up
margin is reported so an orthogonal-grid tie remains explicit.

    python fabric_pose.py RINGS_GATED.json FABRIC.json --rot-prior 0,1 \
        --out pose.json
"""
import argparse
from collections import Counter
import json
import math

import numpy as np
from scipy.signal import correlate
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union


def sample_ring(ring, step=1.0):
    points = [tuple(point) for point in ring]
    if points[0] != points[-1]:
        points.append(points[0])
    sampled = []
    for start, end in zip(points, points[1:]):
        length = math.dist(start, end)
        count = max(1, math.ceil(length / step))
        for index in range(count):
            fraction = index / count
            sampled.append((
                start[0] + fraction * (end[0] - start[0]),
                start[1] + fraction * (end[1] - start[1]),
            ))
    return sampled


def transform_points(points, rotation_deg, translation):
    theta = math.radians(rotation_deg)
    cosine, sine = math.cos(theta), math.sin(theta)
    east, north = translation
    return [
        [cosine * x - sine * y + east, sine * x + cosine * y + north]
        for x, y in points
    ]


def _fabric_id(parcel):
    attrs = parcel.get("attrs", {})
    value = attrs.get("PARCEL_FABRIC_POLY_ID")
    return f"PFP{value}" if value is not None else parcel.get("label", "unknown")


def _polygon(ring):
    polygon = Polygon(ring)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return polygon


def load_subject(artifact):
    if artifact.get("gate", {}).get("status") != "PASS":
        raise ValueError("pose requires an overall PASS gated-ring artifact")
    rings = []
    for result in artifact.get("rings", []):
        if result.get("gate", {}).get("status") != "PASS" or "adjustment" not in result:
            raise ValueError(f"ring {result.get('ring_id', '?')} is not adjusted PASS geometry")
        vertices = result["adjustment"]["vertices"][:-1]
        rings.append({"ring_id": result["ring_id"], "ring": vertices})
    if not rings:
        raise ValueError("gated artifact has no rings")
    return rings


def load_fabric(snapshot):
    records = []
    for parcel in snapshot.get("parcels", []):
        ring = parcel.get("ring") or []
        if len(ring) < 3:
            continue
        polygon = _polygon(ring)
        if polygon.is_empty:
            continue
        records.append({
            "fabric_id": _fabric_id(parcel),
            "label": parcel.get("label"),
            "area_m2": parcel.get("area"),
            "plan_number": parcel.get("attrs", {}).get("PLAN_NUMBER"),
            "parcel_class": parcel.get("attrs", {}).get("PARCEL_CLASS"),
            "context": bool(parcel.get("context")),
            "ring": ring,
            "polygon": polygon,
            "attrs": parcel.get("attrs", {}),
        })
    if not records:
        raise ValueError("fabric snapshot has no usable parcel polygons")
    return records


def correlation_seeds(subject_rings, fabric_records, rotation_degrees,
                      cell_m=1.0, peaks_per_rotation=3):
    """Generate translations from fixed-scale boundary cross-correlation."""
    target = np.array([
        point
        for record in fabric_records
        for point in sample_ring(record["ring"], cell_m)
    ], dtype=float)
    target_origin = target.min(axis=0)
    target_grid = np.zeros((
        int((target[:, 1].max() - target_origin[1]) / cell_m) + 2,
        int((target[:, 0].max() - target_origin[0]) / cell_m) + 2,
    ), dtype=np.float32)
    target_grid[
        ((target[:, 1] - target_origin[1]) / cell_m).astype(int),
        ((target[:, 0] - target_origin[0]) / cell_m).astype(int),
    ] = 1.0
    source_points = [point for ring in subject_rings for point in sample_ring(ring, cell_m)]
    seeds = []
    for rotation in rotation_degrees:
        rotated = np.array(transform_points(source_points, rotation, (0.0, 0.0)))
        source_origin = rotated.min(axis=0)
        source_grid = np.zeros((
            int((rotated[:, 1].max() - source_origin[1]) / cell_m) + 2,
            int((rotated[:, 0].max() - source_origin[0]) / cell_m) + 2,
        ), dtype=np.float32)
        source_grid[
            ((rotated[:, 1] - source_origin[1]) / cell_m).astype(int),
            ((rotated[:, 0] - source_origin[0]) / cell_m).astype(int),
        ] = 1.0
        scores = correlate(target_grid, source_grid, mode="full", method="fft")
        ordered = np.argsort(scores.ravel())[::-1]
        selected = []
        normalization = max(float(source_grid.sum()), 1.0)
        for flat_index in ordered:
            row, column = divmod(int(flat_index), scores.shape[1])
            if any(abs(row - old_row) < 5 and abs(column - old_column) < 5
                   for old_row, old_column in selected):
                continue
            selected.append((row, column))
            north = (target_origin[1]
                     + (row - (source_grid.shape[0] - 1)) * cell_m
                     - source_origin[1])
            east = (target_origin[0]
                    + (column - (source_grid.shape[1] - 1)) * cell_m
                    - source_origin[0])
            seeds.append({
                "rotation_deg": rotation,
                "translation_EN": [float(east), float(north)],
                "correlation": float(scores[row, column]) / normalization,
            })
            if len(selected) >= peaks_per_rotation:
                break
    return seeds, target


def refine_seed(seed, source_points, target_tree, target_points,
                rotation_min, rotation_max, trim=0.75, iterations=30):
    """Trimmed rigid ICP with scale fixed to one and mirror disabled."""
    source = np.asarray(source_points, dtype=float)
    rotation = seed["rotation_deg"]
    translation = np.asarray(seed["translation_EN"], dtype=float)
    keep_count = max(3, int(len(source) * trim))
    for _ in range(iterations):
        transformed = np.asarray(transform_points(source, rotation, translation))
        distances, indexes = target_tree.query(transformed)
        keep = np.argsort(distances)[:keep_count]
        selected_source = source[keep]
        selected_target = target_points[indexes[keep]]
        source_center = selected_source.mean(axis=0)
        target_center = selected_target.mean(axis=0)
        source_zero = selected_source - source_center
        target_zero = selected_target - target_center
        dot = float((source_zero * target_zero).sum())
        cross = float((source_zero[:, 0] * target_zero[:, 1]
                       - source_zero[:, 1] * target_zero[:, 0]).sum())
        next_rotation = min(max(math.degrees(math.atan2(cross, dot)), rotation_min),
                            rotation_max)
        theta = math.radians(next_rotation)
        matrix = np.array([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ])
        next_translation = target_center - source_center @ matrix.T
        movement = abs(next_rotation - rotation) + float(np.linalg.norm(next_translation - translation))
        rotation, translation = next_rotation, next_translation
        if movement < 1e-5:
            break
    transformed = np.asarray(transform_points(source, rotation, translation))
    distances, _ = target_tree.query(transformed)
    return {
        **seed,
        "rotation_deg": float(rotation),
        "translation_EN": [float(translation[0]), float(translation[1])],
        "trimmed_boundary_rms_m": float(np.sqrt(np.mean(np.sort(distances)[:keep_count] ** 2))),
        "refinement": "fixed-scale-trimmed-rigid-icp-v1",
    }


def _union_score(subject_polygons, fabric_records):
    subject_union = unary_union(subject_polygons)
    intersecting = []
    for record in fabric_records:
        overlap = subject_union.intersection(record["polygon"]).area
        if overlap > 1.0:
            intersecting.append((record, overlap))
    if not intersecting:
        return {
            "iou": 0.0,
            "coverage": 0.0,
            "excess_fraction": float("inf"),
            "parcels": [],
        }
    fabric_union = unary_union([record["polygon"] for record, _ in intersecting])
    intersection = subject_union.intersection(fabric_union).area
    union_area = subject_union.union(fabric_union).area
    parcels = [{
        "fabric_id": record["fabric_id"],
        "pid": record["label"],
        "plan_number": record["plan_number"],
        "parcel_class": record["parcel_class"],
        "context": record["context"],
        "overlap_m2": overlap,
        "overlap_of_parcel": overlap / record["polygon"].area,
    } for record, overlap in intersecting]
    plan_counts = Counter(
        parcel["plan_number"] for parcel in parcels
        if parcel["plan_number"] and parcel["overlap_of_parcel"] >= 0.8
    )
    consensus_plan, consensus_count = plan_counts.most_common(1)[0] if plan_counts else (None, 0)
    return {
        "iou": intersection / union_area if union_area else 0.0,
        "coverage": intersection / subject_union.area if subject_union.area else 0.0,
        "excess_fraction": (fabric_union.area - intersection) / subject_union.area,
        "parcels": parcels,
        "held_out_plan_consensus": {
            "plan_number": consensus_plan,
            "parcel_count_at_80pct_overlap": consensus_count,
            "all_counts": dict(plan_counts),
            "used_in_pose_fit": False,
        },
    }


def score_seed(seed, subject, fabric_records, target_tree):
    transformed_rings = [
        transform_points(item["ring"], seed["rotation_deg"], seed["translation_EN"])
        for item in subject
    ]
    polygons = [_polygon(ring) for ring in transformed_rings]
    union_score = _union_score(polygons, fabric_records)
    samples = np.array([point for ring in transformed_rings for point in sample_ring(ring, 1.0)])
    distances, _ = target_tree.query(samples)
    boundary_rms = float(np.sqrt(np.mean(distances ** 2)))
    boundary_p95 = float(np.percentile(distances, 95))
    per_ring = []
    for item, ring, polygon in zip(subject, transformed_rings, polygons):
        ring_hits = []
        for record in fabric_records:
            overlap = polygon.intersection(record["polygon"]).area
            if overlap > 1.0:
                ring_hits.append({
                    "fabric_id": record["fabric_id"],
                    "pid": record["label"],
                    "plan_number": record["plan_number"],
                    "overlap_m2": overlap,
                    "overlap_of_ring": overlap / polygon.area,
                })
        per_ring.append({
            "ring_id": item["ring_id"],
            "ring": ring,
            "area_m2": polygon.area,
            "parcels": sorted(ring_hits, key=lambda hit: -hit["overlap_m2"]),
        })
    return {
        **seed,
        "boundary_rms_m": boundary_rms,
        "boundary_p95_m": boundary_p95,
        "footprint": union_score,
        "rings": per_ring,
    }


def distinct_basins(candidates, translation_separation_m=10.0):
    basins = []
    for candidate in candidates:
        if any(
            math.dist(candidate["translation_EN"], existing["translation_EN"])
            < translation_separation_m
            for existing in basins
        ):
            continue
        basins.append(candidate)
    return basins


def fit_pose(gated_artifact, fabric_snapshot, rot_prior=0.0, rot_tolerance=1.0,
             rotation_step=0.1, cell_m=1.0, peaks_per_rotation=3,
             ambiguity_iou=0.02):
    subject = load_subject(gated_artifact)
    fabric = load_fabric(fabric_snapshot)
    rotations = np.arange(
        rot_prior - rot_tolerance,
        rot_prior + rot_tolerance + rotation_step / 2,
        rotation_step,
    )
    seeds, target_points = correlation_seeds(
        [item["ring"] for item in subject], fabric, rotations,
        cell_m=cell_m, peaks_per_rotation=peaks_per_rotation,
    )
    tree = cKDTree(target_points)
    source_points = [
        point for item in subject for point in sample_ring(item["ring"], 1.0)
    ]
    refined_seeds = [
        refine_seed(
            seed, source_points, tree, target_points,
            rot_prior - rot_tolerance, rot_prior + rot_tolerance,
        )
        for seed in seeds
    ]
    candidates = [score_seed(seed, subject, fabric, tree) for seed in refined_seeds]
    candidates.sort(key=lambda item: (
        -item["footprint"]["iou"],
        -item["footprint"]["coverage"],
        item["trimmed_boundary_rms_m"],
    ))
    basins = distinct_basins(candidates)
    best_free = basins[0]
    # Compare fixed-prior rotation inside the winning spatial basin. A global
    # zero-rotation search can choose a different lattice cell and would mix
    # orientation evidence with correspondence ambiguity.
    zero_seed = {
        "rotation_deg": rot_prior,
        "translation_EN": best_free["translation_EN"],
        "correlation": best_free["correlation"],
    }
    zero_rotation = score_seed(
        refine_seed(
            zero_seed, source_points, tree, target_points, rot_prior, rot_prior,
        ),
        subject, fabric, tree,
    )
    use_fixed_rotation = (
        zero_rotation["footprint"]["iou"] >= best_free["footprint"]["iou"] - 0.005
        and zero_rotation["trimmed_boundary_rms_m"]
        <= best_free["trimmed_boundary_rms_m"] + 0.05
    )
    best = zero_rotation if use_fixed_rotation else best_free
    runner_up = basins[1] if len(basins) > 1 else None
    margin = (best["footprint"]["iou"] - runner_up["footprint"]["iou"]
              if runner_up else None)
    status = "PASS"
    reasons = []
    if best["footprint"]["coverage"] < 0.95:
        status = "UNVALIDATED"
        reasons.append("footprint_coverage_below_0.95")
    if best["trimmed_boundary_rms_m"] > 1.0:
        status = "UNVALIDATED"
        reasons.append("trimmed_boundary_rms_above_1m")
    if best["footprint"]["held_out_plan_consensus"]["parcel_count_at_80pct_overlap"] < 4:
        status = "UNVALIDATED"
        reasons.append("held_out_plan_consensus_below_4")
    if runner_up and margin < ambiguity_iou:
        status = "AMBIGUOUS"
        reasons.append("runner_up_iou_margin_below_threshold")
    return {
        "schema": "plat2json-fabric-pose-v1",
        "status": status,
        "reasons": reasons,
        "constraints": {
            "scale": 1.0,
            "mirror": False,
            "rotation_prior_deg": rot_prior,
            "rotation_tolerance_deg": rot_tolerance,
            "rotation_step_deg": rotation_step,
            "correlation_cell_m": cell_m,
        },
        "best": best,
        "runner_up": runner_up,
        "iou_margin": margin,
        "zero_rotation": zero_rotation,
        "selected_fixed_rotation": use_fixed_rotation,
        "free_vs_zero": ({
            "iou_improvement": best_free["footprint"]["iou"] - zero_rotation["footprint"]["iou"],
            "trimmed_rms_improvement_m": (
                zero_rotation["trimmed_boundary_rms_m"] - best_free["trimmed_boundary_rms_m"]
            ),
        } if zero_rotation else None),
        "candidates": basins[:10],
        "fabric": {
            "provider": fabric_snapshot.get("provider"),
            "epsg": fabric_snapshot.get("epsg"),
            "parcel_count": len(fabric),
            "provenance": fabric_snapshot.get("_provenance"),
        },
    }


def build_plan_json(gated_artifact, pose_result, layer="PROPERTY_LINE"):
    if gated_artifact.get("gate", {}).get("status") != "PASS":
        raise ValueError("plan emission requires a PASS gate")
    if pose_result.get("status") != "PASS":
        raise ValueError("plan emission requires a PASS fabric pose")
    gated_by_id = {ring["ring_id"]: ring for ring in gated_artifact["rings"]}
    polylines = []
    lines = []
    ring_gates = []
    for posed_ring in pose_result["best"]["rings"]:
        ring_id = posed_ring["ring_id"]
        points = [list(point) for point in posed_ring["ring"]]
        closed = points + [list(points[0])]
        polylines.append(closed + [layer])
        for start, end in zip(closed, closed[1:]):
            lines.append([start[0], start[1], end[0], end[1], layer])
        source = gated_by_id[ring_id]
        raw = source["association"]["raw_traverse"]
        ring_gates.append({
            "ring_id": ring_id,
            "status": source["gate"]["status"],
            "raw_misclosure_m": raw["misclosure_m"],
            "raw_area_m2": raw["area_m2"],
            "printed_area_m2": source["gate"]["printed_area_m2"],
            "area_error_m2": source["gate"]["area_error_m2"],
            "adjustment": source["adjustment"]["method"],
        })
    return {
        "schema": "plan2/gated-v1",
        "coordinate_reference_system": f"EPSG:{pose_result['fabric']['epsg']}",
        "gate": {
            "schema": "plat2json-gate-v1",
            "status": "PASS",
            "rings": ring_gates,
        },
        "pose": {
            "schema": pose_result["schema"],
            "status": pose_result["status"],
            "scale": 1.0,
            "mirror": False,
            "rotation_deg": pose_result["best"]["rotation_deg"],
            "translation_EN": pose_result["best"]["translation_EN"],
            "trimmed_boundary_rms_m": pose_result["best"]["trimmed_boundary_rms_m"],
            "iou_margin": pose_result["iou_margin"],
            "held_out_plan_consensus": (
                pose_result["best"]["footprint"]["held_out_plan_consensus"]
            ),
        },
        "polylines": polylines,
        "lines": lines,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rings", help="PASS rings_gated.json")
    parser.add_argument("fabric", help="normalized current-fabric snapshot")
    parser.add_argument("--rot-prior", default="0,1", metavar="DEG,TOL")
    parser.add_argument("--rotation-step", type=float, default=0.1)
    parser.add_argument("--cell", type=float, default=1.0)
    parser.add_argument("--peaks", type=int, default=3)
    parser.add_argument("--out", required=True)
    parser.add_argument("--plan-out", help="write gated posed plan-JSON for LS_IMPORTPLAN")
    args = parser.parse_args(argv)
    prior_parts = [float(value) for value in args.rot_prior.split(",")]
    prior = prior_parts[0]
    tolerance = prior_parts[1] if len(prior_parts) > 1 else 1.0
    with open(args.rings, encoding="utf-8") as handle:
        rings = json.load(handle)
    with open(args.fabric, encoding="utf-8") as handle:
        fabric = json.load(handle)
    result = fit_pose(
        rings, fabric, rot_prior=prior, rot_tolerance=tolerance,
        rotation_step=args.rotation_step, cell_m=args.cell,
        peaks_per_rotation=args.peaks,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    if args.plan_out:
        plan = build_plan_json(rings, result)
        with open(args.plan_out, "w", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2)
    best = result["best"]
    print(f"status: {result['status']}")
    print(f"pose: rot={best['rotation_deg']:.3f} deg "
          f"translation={best['translation_EN']} scale=1 mirror=false")
    print(f"footprint: IoU={best['footprint']['iou']:.3f} "
          f"coverage={best['footprint']['coverage']:.3f} "
          f"boundary_rms={best['boundary_rms_m']:.3f} m "
          f"trimmed={best['trimmed_boundary_rms_m']:.3f} m")
    print(f"runner-up IoU margin: {result['iou_margin']}")
    for ring in best["rings"]:
        identities = [
            f"{parcel['pid']} ({parcel['plan_number']})"
            for parcel in ring["parcels"] if parcel["overlap_of_ring"] >= 0.01
        ]
        print(f"  {ring['ring_id']}: {', '.join(identities) or 'no parcel'}")
    print("->", args.out)
    if args.plan_out:
        print("->", args.plan_out)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
