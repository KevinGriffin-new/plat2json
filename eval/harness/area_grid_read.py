#!/usr/bin/env python3
"""Blind central-parcel lot/area reader for the EPP60196 proposal drawing.

The crop schedule contains positions only, never expected lot IDs or areas.
Exact responses and instrument settings are append-only; deterministic
aggregation happens before any fabric comparison.

    python eval/harness/area_grid_read.py stage PDF --pages 16,27 --out-dir DIR
    python eval/harness/area_grid_read.py read DIR --url http://HOST:8080
    python eval/harness/area_grid_read.py aggregate DIR --out GOLDEN.json
"""
import argparse
import base64
from collections import Counter, defaultdict
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.error
import urllib.request


PROMPT = """Read exactly one proposed parcel from this survey-plan crop.
The small red circle is deliberately placed inside the target parcel. Read the
large lot number and square-metre area printed nearest and directly above the
circle within that same narrow parcel. The area is horizontal text with m²
directly beneath the large lot number. Ignore rotated side dimensions, decimal
edge dimensions, road widths, addresses, and building labels.
Return ONLY one JSON object with this exact schema:
{"status":"ok|none|ambiguous","lot":null,"area_m2":null}
If status is ok, lot must be the printed proposed LOT number and area_m2 must
be the printed parcel area in square metres. Transcribe; do not calculate,
infer a sequence, or guess. If one complete printed pair is clearly nearest
the circle, return it even when neighbouring parcels are also visible. Return
ambiguous only if the circle actually overlaps a boundary, the nearest pair is
unreadable, or two complete pairs are equally near."""

LOT_PROMPT = """Read ONLY the large proposed lot number nearest and directly
above the red circle. Ignore every area, dimension, address, road width, and
building label. The lot number is an integer in the proposal's stated domain.
Return only a JSON object with one key named lot. Its value must be the
transcribed integer, or null if unclear. Do not infer or guess a sequence."""

AREA_PROMPT = """Read ONLY the horizontal parcel area immediately followed by
m² beneath the large lot number nearest and directly above the red circle.
Ignore the lot number itself, all rotated side dimensions, decimal edge
dimensions, road widths, addresses, and labels. Return ONLY {"area_m2": null}
if unclear. Otherwise return the same one-key JSON shape with the transcribed
number as its value. Do not calculate, infer a sequence, or guess."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def source_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def crop_schedule():
    """Normalized centers only; names deliberately contain no expected lot ID."""
    schedule = []
    south_centers = {
        2: 0.638,
        3: 0.662,
        4: 0.683,
        6: 0.726,
        7: 0.748,
        8: 0.768,
    }
    for name, y, x0, x1, count in (
        ("north", 0.385, 0.588, 0.810, 11),
        ("middle", 0.555, 0.588, 0.808, 11),
        ("south", 0.690, 0.600, 0.805, 10),
    ):
        for index in range(count):
            fraction = index / (count - 1) if count > 1 else 0.5
            x = x0 + fraction * (x1 - x0)
            if name == "north" and index == 10:
                x -= 0.010
            elif name == "middle" and index == 8:
                x -= 0.010
            if name == "middle" and index == 10:
                x = 0.796
            if name == "south" and index in south_centers:
                x = south_centers[index]
            item = {
                "target": f"{name}-{index:02d}",
                "center_fraction": [x, y],
            }
            if name == "middle" and index == 10:
                item.update({
                    "center_fraction": [x, 0.530],
                    "marker_offset_px": [0, 50],
                    "crop_px": 140,
                    "mask_x_px": [40, 108],
                })
            if name == "south" and index in {2, 3, 6, 8}:
                precise_x = {2: 0.642, 3: 0.662, 6: 0.726, 8: 0.768}[index]
                item.update({
                    "center_fraction": [precise_x, 0.658],
                    "marker_offset_px": [0, 55],
                    "crop_px": 140,
                })
                if index == 3:
                    item["mask_x_px"] = [44, 114]
            schedule.append(item)
    for index, (x, y) in enumerate(((0.611, 0.265), (0.681, 0.265), (0.748, 0.250))):
        schedule.insert(index, {
            "target": f"top-{index:02d}",
            "center_fraction": [x, y],
            "marker_offset_px": [0, 50] if index == 2 else [0, 0],
            "crop_px": 140 if index == 2 else None,
        })
    schedule.append({"target": "remainder-00", "center_fraction": [0.470, 0.700]})
    return schedule


def stage(pdf_path, pages, out_dir, dpi=300, crop_px=420):
    import fitz
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    document = fitz.open(pdf_path)
    records = []
    for page_index in pages:
        pixmap = document[page_index].get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        for target in crop_schedule():
            size = target.get("crop_px") or crop_px
            center_x = round(target["center_fraction"][0] * image.width)
            center_y = round(target["center_fraction"][1] * image.height)
            left = max(0, min(image.width - size, center_x - size // 2))
            top = max(0, min(image.height - size, center_y - size // 2))
            crop = image.crop((left, top, left + size, top + size))
            marker_offset = target.get("marker_offset_px", [0, 0])
            marker_x = center_x - left + marker_offset[0]
            marker_y = center_y - top + marker_offset[1]
            draw = ImageDraw.Draw(crop)
            if "mask_x_px" in target:
                keep_left, keep_right = target["mask_x_px"]
                draw.rectangle((0, 0, keep_left, size), fill=(255, 255, 255))
                draw.rectangle((keep_right, 0, size, size), fill=(255, 255, 255))
            radius = 10
            draw.ellipse(
                (marker_x - radius, marker_y - radius,
                 marker_x + radius, marker_y + radius),
                outline=(220, 0, 0), width=3,
            )
            crop_id = f"p{page_index}-{target['target']}"
            path = crops_dir / f"{crop_id}.png"
            crop.save(path)
            data = path.read_bytes()
            records.append({
                "crop_id": crop_id,
                "page_zero_based": page_index,
                "target": target["target"],
                "center_fraction": target["center_fraction"],
                "box_px": [left, top, left + size, top + size],
                "marker_px": [marker_x, marker_y],
                "path": str(path.resolve()),
                "sha256": sha256_bytes(data),
            })
    manifest = {
        "schema": "plat2json-central-parcel-crops-v1",
        "source_pdf": str(Path(pdf_path).resolve()),
        "source_pdf_sha256": source_hash(pdf_path),
        "pages_zero_based": pages,
        "duplicate_page_relationship": "correlated duplicate; repeatability evidence only",
        "dpi": dpi,
        "crop_px": crop_px,
        "prompt": PROMPT,
        "prompt_sha256": sha256_bytes(PROMPT.encode()),
        "crops": records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"staged {len(records)} blind target crops -> {out_dir}")


def extract_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def parse_response(text):
    value = extract_object(text)
    if value is None:
        return {"status": "rejected", "reason": "not_json_object"}
    status = str(value.get("status", "")).lower()
    if status in {"none", "ambiguous"}:
        return {"status": status, "lot": None, "area_m2": None}
    if status != "ok":
        return {"status": "rejected", "reason": "invalid_status"}
    try:
        lot = int(str(value.get("lot", "")).strip().replace("LOT", "").strip())
        area_text = str(value["area_m2"]).strip()
        area_match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(?:m(?:²|\^2|2)|sq\.?\s*m)?",
            area_text,
            flags=re.IGNORECASE,
        )
        if not area_match:
            raise ValueError("area is not one metric-area value")
        area = float(area_match.group(1))
    except (KeyError, TypeError, ValueError):
        return {"status": "rejected", "reason": "invalid_lot_or_area"}
    if not 1 <= lot <= 36:
        return {"status": "rejected", "reason": "lot_out_of_domain", "lot": lot}
    if not 150 <= area <= 6000:
        return {"status": "rejected", "reason": "area_out_of_band", "area_m2": area}
    # Independent document-level ranges from the proposal's Subdivision Data
    # Sheet. These are class bands, never per-lot expected values.
    if not (250 <= area <= 400 or 1200 <= area <= 1800 or 5000 <= area <= 6000):
        return {"status": "rejected", "reason": "area_outside_published_class_bands",
                "area_m2": area}
    return {"status": "ok", "lot": lot, "area_m2": area}


def ask(path, url, model, timeout, prompt=PROMPT):
    data = Path(path).read_bytes()
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "max_tokens": 80,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(data).decode(),
            }},
        ]}],
    }).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            output = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {error.code}: {detail}") from None
    return output["choices"][0]["message"]["content"]


def parse_split(lot_text, area_text):
    lot_object = extract_object(lot_text) or {}
    area_object = extract_object(area_text) or {}
    try:
        lot = int(lot_object["lot"])
        area_match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(?:m(?:²|\^2|2)|sq\.?\s*m)?",
            str(area_object["area_m2"]).strip(), flags=re.IGNORECASE,
        )
        if not area_match:
            raise ValueError
        area = float(area_match.group(1))
    except (KeyError, TypeError, ValueError):
        return {"status": "rejected", "reason": "split_read_invalid"}
    return parse_response(json.dumps({"status": "ok", "lot": lot, "area_m2": area}))


def read_crops(out_dir, url, model, timeout=180, limit=0):
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_path = out_dir / "responses.jsonl"
    current_hashes = {crop["crop_id"]: crop["sha256"] for crop in manifest["crops"]}
    completed = set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                split = record.get("split_exact_responses")
                split_current = split and (
                    split.get("lot_prompt_sha256") == sha256_bytes(LOT_PROMPT.encode())
                    and split.get("area_prompt_sha256") == sha256_bytes(AREA_PROMPT.encode())
                )
                if split_current:
                    parsed = parse_split(split["lot"], split["area_m2"])
                else:
                    parsed = parse_response(record.get("exact_response", ""))
                if (current_hashes.get(record["crop_id"]) == record.get("crop_sha256")
                        and record.get("prompt_sha256") == manifest["prompt_sha256"]
                        and parsed.get("status") == "ok"):
                    completed.add(record["crop_id"])
    pending = [crop for crop in manifest["crops"] if crop["crop_id"] not in completed]
    if limit:
        pending = pending[:limit]
    for index, crop in enumerate(pending, 1):
        record = {
            "schema": "plat2json-central-parcel-response-v1",
            "crop_id": crop["crop_id"],
            "page_zero_based": crop["page_zero_based"],
            "target": crop["target"],
            "crop_sha256": crop["sha256"],
            "prompt_sha256": manifest["prompt_sha256"],
            "url": url,
            "model_requested": model,
            "temperature": 0,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        try:
            exact = ask(crop["path"], url, model, timeout)
            record["exact_response"] = exact
            record["parsed"] = parse_response(exact)
            if record["parsed"]["status"] != "ok":
                lot_exact = ask(crop["path"], url, model, timeout, LOT_PROMPT)
                area_exact = ask(crop["path"], url, model, timeout, AREA_PROMPT)
                record["split_exact_responses"] = {
                    "lot": lot_exact,
                    "area_m2": area_exact,
                    "lot_prompt_sha256": sha256_bytes(LOT_PROMPT.encode()),
                    "area_prompt_sha256": sha256_bytes(AREA_PROMPT.encode()),
                }
                record["parsed"] = parse_split(lot_exact, area_exact)
        except Exception as error:  # keep failures resumable and auditable
            record["error"] = f"{type(error).__name__}: {error}"
            record["parsed"] = {"status": "error"}
        with open(raw_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{index:3d}/{len(pending)} {crop['crop_id']}: {record['parsed']}")


def aggregate_records(records, spread_m2=0.2, min_votes=2):
    by_lot = defaultdict(list)
    for record in records:
        parsed = record.get("parsed", {})
        if parsed.get("status") == "ok":
            by_lot[parsed["lot"]].append(record)
    parcels = []
    for lot in range(1, 37):
        observations = by_lot.get(lot, [])
        clusters = []
        for record in observations:
            area = record["parsed"]["area_m2"]
            placed = False
            for cluster in clusters:
                values = [item["parsed"]["area_m2"] for item in cluster]
                if max(values + [area]) - min(values + [area]) <= spread_m2:
                    cluster.append(record)
                    placed = True
                    break
            if not placed:
                clusters.append([record])
        clusters.sort(key=lambda cluster: (-len(cluster), min(
            item["parsed"]["area_m2"] for item in cluster)))
        accepted = clusters[0] if clusters and len(clusters[0]) >= min_votes else None
        conflict = len(clusters) > 1 and len(clusters[1]) >= min_votes
        if accepted and not conflict:
            values = [item["parsed"]["area_m2"] for item in accepted]
            status = "READ"
            area = sum(values) / len(values)
            evidence = [item["crop_id"] for item in accepted]
        else:
            status = "CONFLICT" if observations else "NOT_READ"
            area = None
            evidence = []
        parcels.append({
            "id": f"LOT {lot}",
            "status": status,
            "area": area,
            "evidence": evidence,
            "valid_observations": len(observations),
            "candidate_clusters": [
                [item["parsed"]["area_m2"] for item in cluster] for cluster in clusters
            ],
        })
    return parcels


def compare_fabric_multiset(parcels, fabric_path):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    printed = [parcel["area"] for parcel in parcels
               if parcel["id"] != "LOT 36" and parcel["status"] == "READ"]
    fabric = json.loads(Path(fabric_path).read_text(encoding="utf-8"))
    registered = [
        parcel["area"] for parcel in fabric.get("parcels", [])
        if parcel.get("attrs", {}).get("PARCEL_CLASS") == "Subdivision"
    ]
    if not printed or len(printed) != len(registered):
        return {
            "status": "NOT_COMPARABLE",
            "printed_count": len(printed),
            "fabric_subdivision_count": len(registered),
        }
    costs = np.array([
        [abs(printed_area - fabric_area) / printed_area for printed_area in printed]
        for fabric_area in registered
    ])
    rows, columns = linear_sum_assignment(costs)
    residuals = sorted((float(costs[row, column]), printed[column], registered[row])
                       for row, column in zip(rows, columns))
    return {
        "status": "MULTISET_ONLY_NOT_IDENTITY",
        "fabric_path": str(Path(fabric_path).resolve()),
        "printed_count": len(printed),
        "fabric_subdivision_count": len(registered),
        "within_2pct": sum(error <= 0.02 for error, _, _ in residuals),
        "over_2pct_value_classes": [
            {"printed_area_m2": printed_area, "fabric_area_m2": fabric_area,
             "relative_error": error}
            for error, printed_area, fabric_area in residuals if error > 0.02
        ],
        "warning": "Repeated values make optimal multiset pairs non-identifying; no lot-to-PID claim.",
    }


def aggregate(out_dir, output, fabric_path=None):
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    all_records = [
        json.loads(line) for line in (out_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    current_hashes = {crop["crop_id"]: crop["sha256"] for crop in manifest["crops"]}
    latest = {}
    for record in all_records:
        if (current_hashes.get(record["crop_id"]) == record.get("crop_sha256")
                and record.get("prompt_sha256") == manifest["prompt_sha256"]):
            if "exact_response" in record:
                split = record.get("split_exact_responses")
                split_current = split and (
                    split.get("lot_prompt_sha256") == sha256_bytes(LOT_PROMPT.encode())
                    and split.get("area_prompt_sha256") == sha256_bytes(AREA_PROMPT.encode())
                )
                if split_current:
                    record["parsed"] = parse_split(split["lot"], split["area_m2"])
                else:
                    record["parsed"] = parse_response(record["exact_response"])
            latest[record["crop_id"]] = record
    records = list(latest.values())
    parcels = aggregate_records(records)
    counts = Counter(parcel["status"] for parcel in parcels)
    golden = {
        "schema": "plat2json-printed-areas-v1",
        "status": "BLIND_PARTIAL" if counts["READ"] < 36 else "BLIND_COMPLETE",
        "instrument": {
            "reader": "Qwen2.5-VL-7B via llama.cpp",
            "prompt_sha256": manifest["prompt_sha256"],
            "source_pdf_sha256": manifest["source_pdf_sha256"],
            "pages_zero_based": manifest["pages_zero_based"],
            "page_relationship": manifest["duplicate_page_relationship"],
            "fabric_visible_to_reader_or_aggregator": False,
            "raw_responses": str((out_dir / "responses.jsonl").resolve()),
        },
        "unit": "m2",
        "counts": dict(counts),
        "parcels": parcels,
    }
    if fabric_path:
        golden["fabric_comparison"] = compare_fabric_multiset(parcels, fabric_path)
    output.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"{dict(counts)} -> {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    stage_parser = subparsers.add_parser("stage")
    stage_parser.add_argument("pdf")
    stage_parser.add_argument("--pages", default="16,27")
    stage_parser.add_argument("--out-dir", required=True, type=Path)
    stage_parser.add_argument("--dpi", type=int, default=300)
    stage_parser.add_argument("--crop-px", type=int, default=420)
    read_parser = subparsers.add_parser("read")
    read_parser.add_argument("out_dir", type=Path)
    read_parser.add_argument("--url", default="http://127.0.0.1:8080")
    read_parser.add_argument("--model", default="qwen2.5-vl")
    read_parser.add_argument("--timeout", type=int, default=180)
    read_parser.add_argument("--limit", type=int, default=0)
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("out_dir", type=Path)
    aggregate_parser.add_argument("--out", required=True, type=Path)
    aggregate_parser.add_argument("--fabric", type=Path,
                                  help="optional post-aggregation fabric multiset check")
    args = parser.parse_args(argv)
    if args.command == "stage":
        stage(args.pdf, [int(value) for value in args.pages.split(",")],
              args.out_dir, dpi=args.dpi, crop_px=args.crop_px)
    elif args.command == "read":
        read_crops(args.out_dir, args.url, args.model, args.timeout, args.limit)
    else:
        aggregate(args.out_dir, args.out, args.fabric)


if __name__ == "__main__":
    main()
