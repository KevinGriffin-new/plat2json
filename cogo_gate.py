"""Value-gated label association and closure/area validation for survey rings.

The unadjusted traverse is the evidence. A compass-rule adjustment is emitted
only after that traverse passes; adjustment can never turn a failed read into a
passing one.

    python cogo_gate.py READS.json RINGS.json --printed 2360.0,990.2
    python cogo_gate.py READS.json RINGS.json --printed 2360.0,990.2 \
        --out rings_gated.json
"""
import argparse
from collections import Counter
import itertools
import json
import math
import re


DMS = re.compile(r"^(\d{1,3})[°'](\d{2})['](\d{2})\"?$")
MAX_COMBOS = 1_500_000
DEFAULT_POLICY = {
    "id": "closure-50mm-area-0.2pct-v1",
    "closure_tolerance_m": 0.05,
    "area_tolerance_m2": 0.5,
    "area_tolerance_fraction": 0.002,
}


def _shoelace(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )) / 2.0


def _clean_raw(value):
    return str(value).strip().replace("′", "'").replace("″", '"').replace("”", '"')


def parse_observations(reads):
    """Parse reader output while retaining healing and occurrence provenance.

    Legacy reader output has no label positions, so equal normalized values are
    one association value with an occurrence count. Once positions are banked,
    the position can be included in the observation identity without changing
    the downstream solver contract.
    """
    raws = [_clean_raw(item.get("raw", "")) for item in reads]
    has_359 = any(raw.startswith("359") for raw in raws)
    grouped = {}
    for index, raw in enumerate(raws):
        match = DMS.match(raw)
        if match:
            degrees, minutes, seconds = (int(value) for value in match.groups())
            value = degrees + minutes / 60 + seconds / 3600
            healed = raw
            rule = None
            if raw.startswith("35°") and has_359:
                value = 359 + (value - 35)
                healed = raw.replace("35°", "359°", 1)
                rule = "leading-359-truncation-v1"
            key = ("bearing", round(value, 12), healed)
            grouped.setdefault(key, {
                "id": f"bearing:{healed}",
                "kind": "bearing",
                "value": value,
                "raw": raw,
                "normalized": healed,
                "heal_rule": rule,
                "source_indexes": [],
            })["source_indexes"].append(index)
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if "." not in raw or len(raw.split(".", 1)[1]) != 3:
            continue
        key = ("distance", value, raw)
        grouped.setdefault(key, {
            "id": f"distance:{raw}",
            "kind": "distance",
            "value": value,
            "raw": raw,
            "normalized": raw,
            "heal_rule": None,
            "source_indexes": [],
        })["source_indexes"].append(index)
    observations = list(grouped.values())
    for observation in observations:
        observation["occurrences"] = len(observation["source_indexes"])
    return sorted(observations, key=lambda item: (item["kind"], item["value"], item["id"]))


def ring_courses(points, ang_tol=6.0, min_len=2.0):
    """Merge collinear ring edges without discarding their common-frame pose."""
    raw_edges = []
    for index in range(len(points)):
        start = tuple(points[index])
        end = tuple(points[(index + 1) % len(points)])
        length = math.dist(start, end)
        if length >= 1e-6:
            raw_edges.append({"start": start, "end": end, "source_edges": [index]})
    merged = []
    for edge in raw_edges:
        if merged:
            previous = merged[-1]
            previous_azimuth = math.degrees(math.atan2(
                previous["end"][0] - previous["start"][0],
                previous["end"][1] - previous["start"][1],
            )) % 360
            edge_azimuth = math.degrees(math.atan2(
                edge["end"][0] - edge["start"][0],
                edge["end"][1] - edge["start"][1],
            )) % 360
            delta = abs((edge_azimuth - previous_azimuth + 180) % 360 - 180)
            if delta < ang_tol:
                previous["end"] = edge["end"]
                previous["source_edges"].extend(edge["source_edges"])
                continue
        merged.append(dict(edge))
    if len(merged) > 1:
        last, first = merged[-1], merged[0]
        last_azimuth = math.degrees(math.atan2(
            last["end"][0] - last["start"][0],
            last["end"][1] - last["start"][1],
        )) % 360
        first_azimuth = math.degrees(math.atan2(
            first["end"][0] - first["start"][0],
            first["end"][1] - first["start"][1],
        )) % 360
        if abs((first_azimuth - last_azimuth + 180) % 360 - 180) < ang_tol:
            first["start"] = last["start"]
            first["source_edges"] = last["source_edges"] + first["source_edges"]
            merged.pop()
    courses = []
    for edge in merged:
        dx = edge["end"][0] - edge["start"][0]
        dy = edge["end"][1] - edge["start"][1]
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        courses.append({
            **edge,
            "capture_length": length,
            "capture_azimuth": math.degrees(math.atan2(dx, dy)) % 360,
        })
    return courses


def traverse(courses, origin=(0.0, 0.0), adjusted_vectors=None):
    east, north = origin
    vertices = [(east, north)]
    vectors = []
    for index, course in enumerate(courses):
        if adjusted_vectors is None:
            azimuth = course["azimuth"]
            distance = course["distance"]
            de = distance * math.sin(math.radians(azimuth))
            dn = distance * math.cos(math.radians(azimuth))
        else:
            de, dn = adjusted_vectors[index]
        vectors.append((de, dn))
        east += de
        north += dn
        vertices.append((east, north))
    residual = (east - origin[0], north - origin[1])
    return {
        "origin": list(origin),
        "vertices": [list(point) for point in vertices],
        "vectors": [list(vector) for vector in vectors],
        "residual_EN": list(residual),
        "misclosure_m": math.hypot(*residual),
        "perimeter_m": sum(math.hypot(*vector) for vector in vectors),
        "area_m2": _shoelace(vertices[:-1]),
    }


def compass_adjust(raw_traverse):
    """Apply Bowditch corrections proportional to raw course length."""
    residual_e, residual_n = raw_traverse["residual_EN"]
    lengths = [math.hypot(*vector) for vector in raw_traverse["vectors"]]
    perimeter = sum(lengths)
    if perimeter <= 0:
        raise ValueError("cannot adjust a zero-length traverse")
    corrections = [
        [-residual_e * length / perimeter, -residual_n * length / perimeter]
        for length in lengths
    ]
    adjusted_vectors = [
        [vector[0] + correction[0], vector[1] + correction[1]]
        for vector, correction in zip(raw_traverse["vectors"], corrections)
    ]
    adjusted = traverse(
        [{} for _ in adjusted_vectors],
        tuple(raw_traverse["origin"]),
        adjusted_vectors,
    )
    return {
        "method": "compass-rule-length-proportional-v1",
        "corrections_EN": corrections,
        "vectors": adjusted["vectors"],
        "vertices": adjusted["vertices"],
        "residual_EN": adjusted["residual_EN"],
        "misclosure_m": adjusted["misclosure_m"],
        "area_m2": adjusted["area_m2"],
    }


def gate_traverse(raw_traverse, printed_area, complete=True, policy=None):
    policy = dict(policy or DEFAULT_POLICY)
    area_tolerance = max(
        policy["area_tolerance_m2"],
        abs(printed_area) * policy["area_tolerance_fraction"],
    )
    closure_pass = raw_traverse["misclosure_m"] <= policy["closure_tolerance_m"]
    area_error = raw_traverse["area_m2"] - printed_area
    area_pass = abs(area_error) <= area_tolerance
    if not complete:
        status = "NOT_READ"
    else:
        status = "PASS" if closure_pass and area_pass else "FLAGGED"
    return {
        "status": status,
        "policy": policy,
        "closure_pass": closure_pass,
        "area_pass": area_pass,
        "printed_area_m2": printed_area,
        "area_error_m2": area_error,
        "area_error_fraction": area_error / printed_area if printed_area else None,
        "area_tolerance_m2": area_tolerance,
    }


def _distance_candidates(course, distances):
    length = course["capture_length"]
    singles = sorted(
        (abs(item["value"] - length) / max(item["value"], length), item["value"],
         item["normalized"], (item["id"],))
        for item in distances
    )
    candidates = [candidate for candidate in singles if candidate[0] < 0.05][:3]
    pairs = []
    for first, second in itertools.combinations(distances, 2):
        value = first["value"] + second["value"]
        error = abs(value - length) / max(value, length)
        if error < 0.04:
            pairs.append((error, value,
                          f"{first['normalized']}+{second['normalized']}",
                          (first["id"], second["id"])))
    candidates.extend(sorted(pairs)[:3])
    return candidates or [(0.0, length, f"(capture {length:.2f})", ())]


def _bearing_candidates(course, bearings):
    capture_azimuth = course["capture_azimuth"]
    candidates = sorted(
        (abs((item["value"] - capture_azimuth + 90) % 180 - 90),
         item["value"], item["normalized"], item["id"])
        for item in bearings
    )
    candidates = [candidate for candidate in candidates if candidate[0] < 4.0][:4]
    if not candidates:
        return [(0.0, capture_azimuth, f"(capture {capture_azimuth:.1f})", None)]
    oriented = []
    for error, azimuth, display, observation_id in candidates:
        if abs((azimuth - capture_azimuth + 180) % 360 - 180) > 90:
            azimuth = (azimuth + 180) % 360
        oriented.append((error, azimuth, display, observation_id))
    return oriented


def solve_assignment(course_templates, observations, max_combos=MAX_COMBOS):
    distances = [item for item in observations if item["kind"] == "distance"]
    bearings = [item for item in observations if item["kind"] == "bearing"]
    distance_candidates = [_distance_candidates(course, distances) for course in course_templates]
    bearing_candidates = [_bearing_candidates(course, bearings) for course in course_templates]
    distance_capacity = {item["id"]: item["occurrences"] for item in distances}
    combination_count = math.prod(
        len(dc) * len(bc) for dc, bc in zip(distance_candidates, bearing_candidates)
    )
    if combination_count > max_combos:
        return {
            "status": "NOT_READ",
            "reason": "combination_cap_exceeded",
            "combination_count": combination_count,
            "max_combos": max_combos,
            "bearing_reuse_policy": "allowed-with-positionless-legacy-reads",
        }
    best = None
    for distance_pick in itertools.product(*[range(len(items)) for items in distance_candidates]):
        used = [
            observation_id
            for index, pick in enumerate(distance_pick)
            for observation_id in distance_candidates[index][pick][3]
        ]
        if any(count > distance_capacity[observation_id]
               for observation_id, count in Counter(used).items()):
            continue
        for bearing_pick in itertools.product(*[range(len(items)) for items in bearing_candidates]):
            selected = []
            for index, (distance_index, bearing_index) in enumerate(zip(distance_pick, bearing_pick)):
                dc = distance_candidates[index][distance_index]
                bc = bearing_candidates[index][bearing_index]
                selected.append({
                    "azimuth": bc[1],
                    "distance": dc[1],
                    "distance_display": dc[2],
                    "distance_observation_ids": list(dc[3]),
                    "bearing_display": bc[2],
                    "bearing_observation_id": bc[3],
                    "capture_start": list(course_templates[index]["start"]),
                    "capture_end": list(course_templates[index]["end"]),
                    "capture_length": course_templates[index]["capture_length"],
                    "capture_azimuth": course_templates[index]["capture_azimuth"],
                    "source_edges": course_templates[index]["source_edges"],
                })
            candidate_traverse = traverse(selected, course_templates[0]["start"])
            score = candidate_traverse["misclosure_m"]
            if best is None or score < best[0]:
                best = (score, selected, candidate_traverse)
    if best is None:
        return {
            "status": "NOT_READ",
            "reason": "no_unique_distance_assignment",
            "combination_count": combination_count,
            "max_combos": max_combos,
            "bearing_reuse_policy": "allowed-with-positionless-legacy-reads",
        }
    complete = all(
        course["distance_observation_ids"] and course["bearing_observation_id"]
        for course in best[1]
    )
    return {
        "status": "ASSIGNED" if complete else "NOT_READ",
        "reason": None if complete else "capture_fallback_required",
        "combination_count": combination_count,
        "max_combos": max_combos,
        "bearing_reuse_policy": "allowed-with-positionless-legacy-reads",
        "courses": best[1],
        "raw_traverse": best[2],
    }


def process_ring(ring, observations, printed_area, ring_id, policy=None,
                 max_combos=MAX_COMBOS):
    points = [tuple(point) for point in ring["ring"]]
    templates = ring_courses(points)
    assignment = solve_assignment(templates, observations, max_combos=max_combos)
    result = {
        "ring_id": ring_id,
        "source_area_m2": ring.get("area_m2", _shoelace(points)),
        "source_ring": [list(point) for point in points],
        "association": assignment,
    }
    if "raw_traverse" not in assignment:
        result["gate"] = {
            "status": "NOT_READ",
            "policy": dict(policy or DEFAULT_POLICY),
            "reason": assignment["reason"],
            "printed_area_m2": printed_area,
        }
        return result
    verdict = gate_traverse(
        assignment["raw_traverse"],
        printed_area,
        complete=assignment["status"] == "ASSIGNED",
        policy=policy,
    )
    result["gate"] = verdict
    if verdict["status"] == "PASS":
        result["adjustment"] = compass_adjust(assignment["raw_traverse"])
    return result


def build_artifact(reads, rings, printed_areas, n_rings=2, policy=None,
                   max_combos=MAX_COMBOS):
    observations = parse_observations(reads)
    results = []
    for index, ring in enumerate(rings[:n_rings]):
        ring_id = ring.get("id", f"ring-{index + 1:03d}")
        printed_area = printed_areas[index] if index < len(printed_areas) else ring["area_m2"]
        results.append(process_ring(
            ring, observations, printed_area, ring_id,
            policy=policy, max_combos=max_combos,
        ))
    statuses = [result["gate"]["status"] for result in results]
    overall = "PASS" if statuses and all(status == "PASS" for status in statuses) else (
        "NOT_READ" if any(status == "NOT_READ" for status in statuses) else "FLAGGED"
    )
    return {
        "schema": "plat2json-gated-rings-v1",
        "coordinate_frame": {
            "type": "local-page-derived-metres",
            "axis_order": "east,north",
            "posed": False,
        },
        "gate": {"status": overall, "policy": dict(policy or DEFAULT_POLICY)},
        "observations": observations,
        "rings": results,
    }


def _print_artifact(artifact):
    for result in artifact["rings"]:
        print(f"\n[{result['ring_id']}] source {result['source_area_m2']:.1f} m2")
        assignment = result["association"]
        if "courses" not in assignment:
            print(f"  GATE {result['gate']['status']}: {assignment['reason']} "
                  f"({assignment['combination_count']:,} combinations)")
            continue
        for index, course in enumerate(assignment["courses"], 1):
            print(f"    {index:2d}: az {course['azimuth']:9.4f} "
                  f"d {course['distance']:8.3f}  "
                  f"[{course['distance_display']} | {course['bearing_display']}]")
        raw = assignment["raw_traverse"]
        gate = result["gate"]
        ratio = "exact" if raw["misclosure_m"] <= 1e-12 else \
            f"1:{raw['perimeter_m'] / raw['misclosure_m']:,.0f}"
        print(f"  GATE closure: {raw['misclosure_m'] * 1000:.1f} mm "
              f"over {raw['perimeter_m']:.1f} m ({ratio}) "
              f"[{'PASS' if gate['closure_pass'] else 'FAIL'}]")
        print(f"  GATE area: {raw['area_m2']:.1f} m2 vs "
              f"{gate['printed_area_m2']:.1f} "
              f"({gate['area_error_fraction']:+.2%}) "
              f"[{'PASS' if gate['area_pass'] else 'FAIL'}]")
        print(f"  VERDICT: {gate['status']}")
    print(f"\noverall: {artifact['gate']['status']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reads", help="_vlm_reads.json from vlm_read.py")
    parser.add_argument("rings", help="subject_rings.json from subject_rings.py")
    parser.add_argument("--printed", default="",
                        help="comma-separated printed areas matched to input ring order")
    parser.add_argument("--n-rings", type=int, default=2)
    parser.add_argument("--max-combos", type=int, default=MAX_COMBOS)
    parser.add_argument("--out", help="write gated common-frame ring artifact")
    args = parser.parse_args(argv)
    with open(args.reads, encoding="utf-8") as handle:
        reads = json.load(handle)
    with open(args.rings, encoding="utf-8") as handle:
        rings = json.load(handle)
    printed = [float(value) for value in args.printed.split(",") if value.strip()]
    artifact = build_artifact(
        reads, rings, printed, n_rings=args.n_rings, max_combos=args.max_combos,
    )
    _print_artifact(artifact)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2, ensure_ascii=False)
        print("->", args.out)
    return 0 if artifact["gate"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
