#!/usr/bin/env python3
"""Geometry-aware crops and format checks for VLM / OCR plat reading.

Tight, upright face/label chips and a rotate-and-retry policy that deskews
a crop to the nearest line direction (plus 90/180 variants). No sheet keys
and no 482-specific coordinates. Used by vlm_read.py and read_lot_crops.py.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Optional

# Bearing: N/S dd°mm'ss" E/W (spaces optional; ASCII or typographic marks).
BEARING_RE = re.compile(
    r"""^\s*[NS]
        \s*\d{1,3}\s*[°o\s]\s*\d{1,2}
        (?:\s*['′]\s*\d{0,2}(?:\.\d+)?\s*[\"″"]?)?
        \s*[EW]\s*$""",
    re.I | re.X,
)
# Also accept "N 12-34-56 E" and "N12°34'56\"E"
BEARING_LOOSE_RE = re.compile(
    r"""[NS]\s*\d{1,3}\s*[°o\- ]\s*\d{1,2}
        (?:\s*['′\- ]\s*\d{0,2}(?:\.\d+)?)?
        \s*[\"″"]?\s*[EW]""",
    re.I | re.X,
)
# Distance: a surveyed length, not a sheet/plan number.
DISTANCE_RE = re.compile(
    r"""^\s*\d+\.\d{1,4}\s*(?:['′]|ft|FT|feet)?\s*$"""
)
# Curve-table-ish: R=/L=/delta, or a row of several numbers with a degree mark.
CURVE_RE = re.compile(
    r"(?:\b(?:R|L|DELTA|Δ|ARC|CH)\s*[=:]?\s*\d)|(?:\d{1,3}\s*°\s*\d{1,2})",
    re.I,
)

LOT_TEXT_RE = re.compile(r"\b(LOT|TRACT|PARCEL|BLOCK)\b", re.I)


def validate_bearing(raw: str) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    s = raw.strip()
    if BEARING_RE.match(s):
        return True
    return bool(BEARING_LOOSE_RE.search(s) and re.search(r"[NS]", s, re.I)
                and re.search(r"[EW]", s, re.I))


def validate_distance(raw: str) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    return bool(DISTANCE_RE.match(raw.strip()))


def validate_curve(raw: str) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    return bool(CURVE_RE.search(raw))


def validate_item(item: dict) -> bool:
    raw = str(item.get("raw") or "")
    kind = (item.get("kind") or "").lower()
    if kind == "bearing":
        return validate_bearing(raw)
    if kind == "distance":
        return validate_distance(raw)
    if kind in {"curve", "curve_table", "table"}:
        return validate_curve(raw)
    # Unknown kind: accept if any format matches.
    return validate_bearing(raw) or validate_distance(raw) or validate_curve(raw)


def count_valid_items(items: Iterable[dict]) -> int:
    return sum(1 for it in items if isinstance(it, dict) and validate_item(it))


def is_weak_course_read(items) -> bool:
    """Empty, or nothing that passes a format check."""
    if not items:
        return True
    return count_valid_items(items) == 0


def is_weak_lot_read(rec: dict) -> bool:
    if not rec:
        return True
    lot = rec.get("lot") or rec.get("id")
    printed = rec.get("printed") or rec.get("sqft") or rec.get("acres") or rec.get("sqm")
    return not lot and not printed


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def pt2m(plot_scale: float) -> float:
    return 25.4 / 72.0 / 1000.0 * float(plot_scale)


def plan_xy_to_px(x, y, page_h_pt, dpi, plot_scale):
    s = pt2m(plot_scale)
    x_pt = x / s
    y_pt = page_h_pt - (y / s)
    k = dpi / 72.0
    return x_pt * k, y_pt * k


def face_ring_xy(cycle, nodes, edges):
    pts = []
    for ei, fwd in cycle:
        pts.append(tuple(nodes[edges[ei]["a"] if fwd else edges[ei]["b"]]))
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


def face_ring_px(cycle, nodes, edges, page_h_pt, dpi, plot_scale):
    return [plan_xy_to_px(x, y, page_h_pt, dpi, plot_scale)
            for x, y in face_ring_xy(cycle, nodes, edges)]


def polygon_bbox(pts, pad_px=0, W=None, H=None):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = min(xs) - pad_px, min(ys) - pad_px
    x1, y1 = max(xs) + pad_px, max(ys) + pad_px
    if W is not None:
        x0, x1 = max(0, x0), min(W, x1)
    if H is not None:
        y0, y1 = max(0, y0), min(H, y1)
    return int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))


def tight_face_crop(img, ring_px, pad_frac=0.08, min_pad_px=24, max_pad_px=80, mask_outside=True):
    """Crop the face bbox with a relative pad; optionally bleach pixels outside the ring.

    Returns (crop_rgb_or_gray, (x0,y0,x1,y1) in page-pixel space).
    """
    import numpy as np
    H, W = img.shape[:2]
    xs = [p[0] for p in ring_px]
    ys = [p[1] for p in ring_px]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    pad = int(round(pad_frac * max(bw, bh)))
    pad = max(min_pad_px, min(max_pad_px, pad))
    x0, y0, x1, y1 = polygon_bbox(ring_px, pad_px=pad, W=W, H=H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, (x0, y0, x1, y1)
    crop = img[y0:y1, x0:x1].copy()
    if mask_outside and len(ring_px) >= 3:
        import cv2
        local = np.array([[int(round(x - x0)), int(round(y - y0))] for x, y in ring_px],
                         dtype=np.int32)
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [local], 255)
        # A small dilate so strokes on the boundary stay visible.
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        if crop.ndim == 2:
            crop = np.where(mask > 0, crop, np.uint8(255))
        else:
            crop = crop.copy()
            crop[mask == 0] = 255
    return crop, (x0, y0, x1, y1)


def longest_edge_angle_deg(ring_px):
    """Angle in degrees of the longest ring edge (atan2 dy, dx), 0 = +x."""
    best, ang = 0.0, 0.0
    for (x0, y0), (x1, y1) in zip(ring_px, ring_px[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L > best:
            best = L
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return ang


def segs_in_rect(lines, rect, page_h_pt, dpi, plot_scale, min_len_px=8):
    """Plan-metre lines whose midpoint falls in a page-pixel rect (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = rect
    out = []
    for row in lines or []:
        if len(row) < 4:
            continue
        mx = (float(row[0]) + float(row[2])) / 2.0
        my = (float(row[1]) + float(row[3])) / 2.0
        px, py = plan_xy_to_px(mx, my, page_h_pt, dpi, plot_scale)
        if x0 <= px <= x1 and y0 <= py <= y1:
            p0 = plan_xy_to_px(float(row[0]), float(row[1]), page_h_pt, dpi, plot_scale)
            p1 = plan_xy_to_px(float(row[2]), float(row[3]), page_h_pt, dpi, plot_scale)
            L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if L >= min_len_px:
                out.append((p0, p1, L))
    return out


def dominant_line_angle_deg(seg_px, min_count=1):
    """Length-weighted angle of the longest-ish line group, in (-90, 90]."""
    if not seg_px:
        return None
    # Use the single longest segment — survey labels usually follow a course.
    p0, p1, L = max(seg_px, key=lambda t: t[2])
    ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    # Fold to (-90, 90] so "align horizontal" has a stable representative.
    while ang <= -90:
        ang += 180
    while ang > 90:
        ang -= 180
    return ang


def rotate_array(img, angle_deg, fill=255):
    """Rotate around centre, expand canvas, fill with white. angle_deg is CCW."""
    from PIL import Image
    import numpy as np
    if abs(angle_deg) < 0.5:
        return img
    im = Image.fromarray(img)
    if im.mode not in ("L", "RGB"):
        im = im.convert("RGB")
    fillcolor = fill if im.mode == "L" else (fill, fill, fill)
    rot = im.rotate(-angle_deg, expand=True, fillcolor=fillcolor, resample=Image.BICUBIC)
    return np.asarray(rot)


def rotation_variants(img, line_angle_deg=None):
    """Yield (tag, image) for the original, a deskew, and 90/180 siblings.

    If `line_angle_deg` is the direction of a nearby survey line (page pixels,
    +x = 0, +y down), deskewing by that angle lays the line (and labels
    written along it) close to horizontal.
    """
    seen = set()
    variants = [("orig", 0.0)]
    if line_angle_deg is not None:
        # Align the line to horizontal.
        variants.append(("deskew", line_angle_deg))
        variants.append(("deskew+90", line_angle_deg + 90.0))
        variants.append(("deskew+180", line_angle_deg + 180.0))
        variants.append(("deskew-90", line_angle_deg - 90.0))
    else:
        variants.extend([("rot90", 90.0), ("rot180", 180.0), ("rot270", 270.0)])
    for tag, ang in variants:
        # Quantize to 0.5° so near-duplicates collapse.
        key = round(ang % 360.0, 1)
        if key in seen or (key + 360) % 360 in seen:
            continue
        seen.add(key % 360)
        yield tag, rotate_array(img, ang) if abs(ang) >= 0.5 else img


def lot_label_words_in_face(words_m, ring_xy, plot_scale=250.0):
    """PDF words (plan metres) whose centre sits inside the face ring."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    if not words_m or len(ring_xy) < 3:
        return []
    contour = np.array(ring_xy, dtype=np.float32).reshape((-1, 1, 2))
    hits = []
    for w in words_m:
        if not LOT_TEXT_RE.search(w.get("text") or ""):
            continue
        r = cv2.pointPolygonTest(contour, (float(w["x"]), float(w["y"])), False)
        if r >= 0:
            hits.append(w)
    return hits


def crop_around_point(img, x, y, half_w, half_h):
    H, W = img.shape[:2]
    x0 = max(0, int(x - half_w))
    y0 = max(0, int(y - half_h))
    x1 = min(W, int(x + half_w))
    y1 = min(H, int(y + half_h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, (x0, y0, x1, y1)
    return img[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)
