#!/usr/bin/env python3
"""vlm_ground.py - prototype single-pass 2D bbox grounding on patch-aligned tiles.

Instead of cropping and reading every atomic edge individually (O(N_edges) VLM
calls), asks Qwen2.5-VL once per 28px-patch-aligned tile (896 or 1120 px) for
`[{"raw", "kind", "bbox"}]`, projects each bbox back to page points, and binds
grounded labels to the nearest planar edge. Returns both `_assoc_reads.json`
compatible per-edge reads and the subset of fallback edge IDs (edges on
unclosed/flagged rings or missing courses) where targeted edge-crops should run.

    python eval/harness/vlm_ground.py <slug> --key _assoc_key.json
        [--max-side 1120] [--coord-mode pixel|norm1000] [--url http://127.0.0.1:8080]
"""
import argparse
import base64
import io
import json
import math
import os
import re
import sys
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SCORE_DIR = os.path.normpath(os.path.join(HERE, "..", "score"))
if SCORE_DIR not in sys.path:
    sys.path.insert(0, SCORE_DIR)

import score_run  # noqa: E402
import vlm_read   # noqa: E402

PATCH_STRIDE = 28  # Qwen2.5-VL native visual patch merge stride (14 * 2)

GROUND_PROMPT = (
    "Read the image: a tile cropped from a survey plan.\n\n"
    "Transcribe ONLY the dimension annotations written along the survey lines:\n"
    "(1) bearings in degrees-minutes-seconds (quadrant bearing or plain azimuth); and\n"
    "(2) line distances written as plain decimal numbers.\n"
    "For each label, also output its tight bounding box [x1, y1, x2, y2] in image "
    "pixel coordinates.\n\n"
    "IGNORE title blocks, lot names, areas, road names, scale bars, and notes.\n"
    'Return ONLY a JSON array; each item '
    '{"raw":"<exact text>","kind":"bearing"|"distance","bbox":[x1,y1,x2,y2]}.\n'
    "No prose, no code fence. If nothing is legible, return []."
)

GROUND_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "survey_grounded_labels",
        "strict": True,
        "schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "raw": {"type": "string"},
                    "kind": {"type": "string", "enum": ["bearing", "distance"]},
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["raw", "kind", "bbox"],
                "additionalProperties": False,
            },
        },
    },
}


def snap_patch_size(w, h, max_side=1120, stride=PATCH_STRIDE):
    """Downscale (w, h) so max side <= max_side and both dims snap to stride."""
    if max_side and max(w, h) > max_side:
        s = max_side / max(w, h)
        w, h = w * s, h * s
    nw = max(stride, int(round(w / stride)) * stride)
    nh = max(stride, int(round(h / stride)) * stride)
    if max_side and max(nw, nh) > max_side:
        # Step down by one stride so we never exceed max_side
        cap = (max_side // stride) * stride
        nw, nh = min(nw, cap), min(nh, cap)
    return nw, nh


def encode_patch_tile(path, max_side=1120, autocontrast=False):
    """Encode tile resized to Qwen2.5-VL 28px-aligned dims; return (b64, orig_wh, enc_wh)."""
    from PIL import Image, ImageOps
    im = Image.open(path).convert("RGB")
    orig_w, orig_h = im.size
    if autocontrast:
        im = ImageOps.autocontrast(im, cutoff=1)
    nw, nh = snap_patch_size(orig_w, orig_h, max_side=max_side)
    if (nw, nh) != (orig_w, orig_h):
        im = im.resize((nw, nh), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), (orig_w, orig_h), (nw, nh)


def ground_tile(path, url, model="qwen2.5-vl", max_side=1120, temp=0.0,
                timeout=180, *, max_tokens=2048, repeat_penalty=1.08,
                presence_penalty=0.0, autocontrast=False, coord_mode="pixel"):
    """Single-pass grounded read on one patch-aligned tile.

    Returns list of {raw, kind, bbox_orig: [x1, y1, x2, y2]} in original tile px.
    """
    b64, (ow, oh), (ew, eh) = encode_patch_tile(
        path, max_side=max_side, autocontrast=autocontrast
    )
    payload = {
        "model": model,
        "temperature": temp,
        "max_tokens": max_tokens,
        "repeat_penalty": repeat_penalty,
        "presence_penalty": presence_penalty,
        "response_format": GROUND_SCHEMA,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": GROUND_PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
    }
    try:
        out = vlm_read._post_chat(url, payload, timeout)
    except urllib.error.HTTPError as e:
        if e.code in (400, 500):
            payload.pop("response_format", None)
            out = vlm_read._post_chat(url, payload, timeout)
        else:
            detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None
    choice = out["choices"][0]
    txt = choice["message"]["content"] or ""
    raw_items, salvaged = vlm_read._extract_array_info(txt)
    if choice.get("finish_reason") == "length" or salvaged:
        sys.stderr.write(
            f"  WARN {os.path.basename(path)} finish={choice.get('finish_reason')!r} "
            f"salvaged={salvaged} items={len(raw_items)}\n"
        )
    sx = ow / (1000.0 if coord_mode == "norm1000" else float(ew))
    sy = oh / (1000.0 if coord_mode == "norm1000" else float(eh))
    clean = []
    for it in raw_items:
        if not isinstance(it, dict) or "raw" not in it:
            continue
        bb = it.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4):
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bb)
        except (TypeError, ValueError):
            continue
        clean.append({
            "raw": str(it["raw"]),
            "kind": str(it.get("kind", "")),
            "bbox": [round(x1 * sx, 2), round(y1 * sy, 2),
                     round(x2 * sx, 2), round(y2 * sy, 2)],
        })
    return clean


def bind_grounded_to_edges(grounded_pt, edges_pt, max_perp_pt=25.0,
                           proj_lo=-0.15, proj_hi=1.15, theta=0.0):
    """Bind page-point grounded labels `{raw, kind, cx, cy}` to nearest edges.

    Returns (assoc_reads_dict, unbound_labels) where `assoc_reads_dict` uses
    `seg_NNNN_w0` keys directly consumable by `cogo_assemble.py`.
    """
    reads = {}
    unbound = []
    for lab in grounded_pt:
        cx, cy = lab["cx"], lab["cy"]
        kind = lab.get("kind", "")
        b_cands = score_run.dms_cands(lab["raw"]) if kind == "bearing" else []
        best_ei, best_d = None, max_perp_pt
        for ei, (x0, y0, x1, y1) in enumerate(edges_pt):
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            if L <= 1e-6:
                continue
            t = ((cx - x0) * dx + (cy - y0) * dy) / (L * L)
            if not (proj_lo <= t <= proj_hi):
                continue
            px, py = x0 + t * dx, y0 + t * dy
            d = math.hypot(cx - px, cy - py)
            if d > best_d:
                continue
            if b_cands:
                # Filter by bearing-vs-edge axis consistency (mod 180)
                seg_az = (math.degrees(math.atan2(dx, -dy)) + theta) % 180.0
                if not any(min(abs(a - seg_az) % 180.0,
                               180.0 - abs(a - seg_az) % 180.0) <= 15.0
                           for a in b_cands):
                    continue
            best_d, best_ei = d, ei
        if best_ei is None:
            unbound.append(lab)
        else:
            key = f"seg_{best_ei:04d}_w0"
            reads.setdefault(key, []).append({"raw": lab["raw"], "kind": kind})
    return reads, unbound


def fallback_edge_ids(faces, courses, rings):
    """Identify edge IDs needing targeted edge-crop fallback: any edge on a face
    that lacks a complete clean course or belongs to an out-of-tolerance ring."""
    clean_complete = set()
    for c in courses:
        if "azimuth" in c and "distance" in c and not c.get("flags"):
            clean_complete.add(c["seg"])
    bad_ring_edges = set()
    for r in rings:
        mis = r.get("misclosure", 0.0)
        per = max(r.get("perimeter", 0.0), 1e-9)
        legs = max(r.get("legs", 1), 1)
        if mis > 0.02 * math.sqrt(legs) and (mis / per) > 1e-4:
            bad_ring_edges.update(r.get("segs", []))
    needed = set(bad_ring_edges)
    for face in faces:
        for ei, _ in face:
            if ei not in clean_complete:
                needed.add(ei)
    return sorted(needed)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tile", help="tile PNG to run single-pass bbox grounding on")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen2.5-vl")
    ap.add_argument("--max-side", type=int, default=1120,
                    help="28px-aligned target long side (default 1120; 896 for faster pass)")
    ap.add_argument("--coord-mode", choices=["pixel", "norm1000"], default="pixel")
    ap.add_argument("--autocontrast", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    items = ground_tile(
        a.tile, a.url, model=a.model, max_side=a.max_side,
        autocontrast=a.autocontrast, coord_mode=a.coord_mode,
    )
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=1, ensure_ascii=False)
        print(f"-> {a.out}: {len(items)} grounded labels")
    else:
        print(json.dumps(items, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
