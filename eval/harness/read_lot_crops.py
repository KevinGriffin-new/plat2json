#!/usr/bin/env python3
"""Tight geometry-aware lot/tract ID crops -> VLM, one face at a time.

Replaces the 150-pt radius centroid crop: each plat2json face is cropped
tightly around its interior (optionally masked to the face, optionally
refined around a text-layer LOT/TRACT word) and the VLM is asked only
for that face's identifier and printed area. Native per-face IDs are
kept for association; Hungarian is used only to validate areas.

    python eval/harness/read_lot_crops.py <plan.pdf> \\
        --plan out/geom.json --page 14 --plot-scale 1000 \\
        --url http://192.168.50.219:8080 --out lot_reads.json \\
        --golden eval/goldens/epp27233.printed_areas.partial.json \\
        --rotate-retry --max-side 1200

Tune only on declared dev keys. Held-out frozen sheets are a check, once.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import geom_crops as GC
import assoc_assign as AA

LOT_AREA_PROMPT = (
    "Read the image at {tile}. This is a crop from the interior of one parcel "
    "on a survey plat. Transcribe the lot or tract identifier and the printed "
    "parcel area if they are visible. The identifier looks like LOT n or "
    "TRACT X. The area looks like n sq.ft., n acres, or n m2. "
    "Copy only digits printed on the plat; do not invent or copy placeholders, "
    "and do not compute or convert. If a field is not visible, use null. "
    'Return ONLY JSON '
    '{"lot":"<id or null>","sqft":<number or null>,"acres":<number or null>,'
    '"sqm":<number or null>}. No prose, no fence.'
)


def _parse_lot_area_txt(txt):
    lot = None
    m = re.search(r'"lot"\s*:\s*"(.*?)"', txt)
    if m:
        lot = AA.normalize_lot_id(m.group(1))
    elif re.search(r'"lot"\s*:\s*null', txt, re.I) is None:
        m = re.search(r'"lot"\s*:\s*([0-9]+)', txt)
        if m:
            lot = AA.normalize_lot_id(m.group(1))
    sqft = acres = sqm = None
    m = re.search(r'"sqft"\s*:\s*"?([\d,]+(?:\.\d+)?)"?', txt)
    if m:
        sqft = float(m.group(1).replace(",", ""))
    m = re.search(r'"acres"\s*:\s*"?([\d.]+)"?', txt)
    if m:
        acres = float(m.group(1))
    m = re.search(r'"sqm"\s*:\s*"?([\d,]+(?:\.\d+)?)"?', txt)
    if m:
        sqm = float(m.group(1).replace(",", ""))
    printed, units = None, None
    if sqft:
        printed, units = sqft, "sqft"
    elif acres:
        printed, units = acres * 43560.0, "sqft_from_acres"
    elif sqm:
        printed, units = sqm, "sqm"
    return {"lot": lot, "printed": printed, "units": units,
            "sqft": sqft, "acres": acres, "sqm": sqm, "raw": txt}


def _encode(arr, max_side):
    from PIL import Image
    im = Image.fromarray(arr).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _chat(arr, prompt, url, max_side, model="qwen2.5-vl", timeout=180):
    body = json.dumps({
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + _encode(arr, max_side)}},
        ]}],
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None
    return out["choices"][0]["message"]["content"]


# A lot/tract token, a bare lot number, or a single tract letter.
_LABEL_TOKEN_RE = re.compile(
    r"^(?:LOT|TRACT|PARCEL|BLOCK|RESERVE|[0-9]{1,6}[A-Z]?|[A-Z])$", re.I)


def _transform_page_xy(pg, x, y):
    """Map a PDF-space point into the visible page.rect (handles /Rotate)."""
    import fitz
    pt = fitz.Point(x, y) * pg.rotation_matrix
    return pt.x, pt.y


def load_lot_words_px(pdf, page, dpi):
    """Text-layer words in *rendered* page pixels (y down). Empty on image-only sheets.

    get_text('words') is in unrotated mediabox space; a /Rotate 90 page (epp
    p14 is one) is rendered via page.rect, so we apply rotation_matrix before
    converting to pixels. Otherwise labels land off the pixmap and never
    attach to a face.
    """
    import fitz
    doc = fitz.open(pdf)
    try:
        pg = doc[page]
        ox, oy = pg.rect.x0, pg.rect.y0
        sc = dpi / 72.0
        words = []
        for w in pg.get_text("words") or []:
            x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
            # Transform all four corners, then take the axis-aligned box in
            # visible page space (rotation can swap width/height).
            corners = [
                _transform_page_xy(pg, x0, y0),
                _transform_page_xy(pg, x1, y0),
                _transform_page_xy(pg, x0, y1),
                _transform_page_xy(pg, x1, y1),
            ]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            vx0, vy0, vx1, vy1 = min(xs), min(ys), max(xs), max(ys)
            words.append({
                "text": text,
                "x": ((vx0 + vx1) / 2.0 - ox) * sc,
                "y": ((vy0 + vy1) / 2.0 - oy) * sc,
                "x0": (vx0 - ox) * sc, "y0": (vy0 - oy) * sc,
                "x1": (vx1 - ox) * sc, "y1": (vy1 - oy) * sc,
            })
        return words
    finally:
        doc.close()


def words_in_ring_px(words, ring_px, pad_px=60):
    """Label-like text-layer tokens inside the face, or within pad_px of it.

    Includes bare lot numbers and tract letters, not only the word LOT/TRACT:
    many plats (and messy text layers) print just the number in the parcel.
    A modest pad catches labels that sit just outside the vector ring.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    if not words or len(ring_px) < 3:
        return []
    contour = np.array([[p[0], p[1]] for p in ring_px], dtype=np.float32).reshape((-1, 1, 2))
    hits = []
    for w in words:
        tok = (w.get("text") or "").strip()
        if not (_LABEL_TOKEN_RE.match(tok) or GC.LOT_TEXT_RE.search(tok)):
            continue
        d = cv2.pointPolygonTest(contour, (float(w["x"]), float(w["y"])), True)
        if d >= -pad_px:
            hits.append(w)
    return hits


def render_page(pdf, page, dpi):
    import fitz
    import numpy as np
    pix = fitz.open(pdf)[page].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def choose_crop(img, ring_px, label_words=None):
    """Tight masked face crop; if a LOT/TRACT word sits in the face, also
    return a tighter chip around that word (higher relative resolution).
    """
    face, box = GC.tight_face_crop(img, ring_px)
    label = None
    label_box = None
    if label_words:
        # pad around the union of LOT/TRACT word boxes, still clipped to face bbox
        xs0 = [w["x0"] for w in label_words]
        ys0 = [w["y0"] for w in label_words]
        xs1 = [w["x1"] for w in label_words]
        ys1 = [w["y1"] for w in label_words]
        pad = 24
        x0, y0 = min(xs0) - pad, min(ys0) - pad
        x1, y1 = max(xs1) + pad, max(ys1) + pad
        # Expand a little so a following number ('12') next to 'LOT' stays in.
        w = x1 - x0
        h = y1 - y0
        x0 -= 0.6 * w
        x1 += 0.6 * w
        y0 -= 0.4 * h
        y1 += 0.4 * h
        H, W = img.shape[:2]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            label = img[y0:y1, x0:x1].copy()
            label_box = (x0, y0, x1, y1)
    return face, box, label, label_box


def score_lot_read(rec):
    """Higher is better. Prefer a parsed lot id, then a printed area."""
    n = 0
    if rec.get("lot"):
        n += 2
    if rec.get("printed"):
        n += 1
    return n


def read_one_crop(arr, tag, url, max_side, rotate_retry=True, line_angle=None,
                  sleep_s=0.15):
    prompt = LOT_AREA_PROMPT.replace("{tile}", tag)
    traces = []
    first_txt = _chat(arr, prompt, url, max_side)
    first = _parse_lot_area_txt(first_txt)
    first["tag"] = "orig"
    traces.append({"tag": "orig", "lot": first.get("lot"),
                   "printed": first.get("printed"), "raw": first_txt})
    best = first
    best_s = score_lot_read(first)
    if rotate_retry and GC.is_weak_lot_read(first):
        for tag_r, im in GC.rotation_variants(arr, line_angle):
            if tag_r == "orig":
                continue
            time.sleep(sleep_s)
            txt = _chat(im, prompt, url, max_side)
            rec = _parse_lot_area_txt(txt)
            rec["tag"] = tag_r
            traces.append({"tag": tag_r, "lot": rec.get("lot"),
                           "printed": rec.get("printed"), "raw": txt})
            s = score_lot_read(rec)
            if s > best_s:
                best, best_s = rec, s
    best["first"] = {"lot": first.get("lot"), "printed": first.get("printed"),
                     "units": first.get("units")}
    best["trace"] = traces
    return best


def score_against_golden(reads, golden_path):
    """Lot-ID recall as a set: how many golden IDs appear in native-per-face reads.

    Hungarian is reported separately on printed areas only (identity is native).
    """
    gold = json.load(open(golden_path, encoding="utf-8"))
    parcels = gold.get("parcels") or gold.get("lots") or []
    want = []
    areas = {}
    for p in parcels:
        pid = AA.normalize_lot_id(p.get("id") or p.get("lot"))
        if not pid:
            continue
        want.append(pid)
        areas[pid] = p.get("sqft") or p.get("area")
    got = [AA.normalize_lot_id(r.get("id") or r.get("lot")) for r in reads]
    got_set = {g for g in got if g}
    want_set = set(want)
    hit = sorted(want_set & got_set)
    miss = sorted(want_set - got_set)
    extra = sorted(got_set - want_set)
    # printed-area agreement on IDs that both sides have, 3% rel (same as native_validate)
    area_ok = area_n = 0
    for r in reads:
        pid = AA.normalize_lot_id(r.get("id") or r.get("lot"))
        if pid in areas and r.get("printed") and areas[pid]:
            area_n += 1
            if abs(r["printed"] - areas[pid]) / areas[pid] < 0.03:
                area_ok += 1
    return {
        "n_golden": len(want_set),
        "n_faces": len(reads),
        "n_reads_with_id": sum(1 for g in got if g),
        "id_recall": (len(hit) / len(want_set)) if want_set else None,
        "hit": hit, "miss": miss, "extra": extra,
        "printed_area_agree": f"{area_ok}/{area_n}",
        "golden": os.path.abspath(golden_path),
        "golden_status": gold.get("_status"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--plan", required=True, help="plat2json geometry JSON")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=250)
    ap.add_argument("--plot-scale", type=float, default=250.0)
    ap.add_argument("--url", default="http://192.168.50.219:8080")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop-dir", default=None)
    ap.add_argument("--max-side", type=int, default=1200,
                    help="existing lot-crop setting (course tiles stay at 896)")
    ap.add_argument("--rotate-retry", action="store_true")
    ap.add_argument("--no-mask", action="store_true",
                    help="do not bleach pixels outside the face ring")
    ap.add_argument("--golden", default=None,
                    help="printed-area / lot-id key (dev or a declared check)")
    ap.add_argument("--sleep", type=float, default=0.15,
                    help="pause between VLM calls (seconds)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    faces, nodes, edges, meta = AA.extract_faces(a.plan)
    if a.limit:
        faces = faces[:a.limit]
    img = render_page(a.pdf, a.page, a.dpi)
    import fitz
    page_h_pt = fitz.open(a.pdf)[a.page].rect.height
    try:
        words = load_lot_words_px(a.pdf, a.page, a.dpi)
    except Exception as e:  # noqa: BLE001
        print(f"  [words] {e}; continuing without text-layer chips")
        words = []
    crop_dir = a.crop_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), "lot_crops")
    os.makedirs(crop_dir, exist_ok=True)

    print(f"[{os.path.basename(a.pdf)} p{a.page}] {len(faces)} faces, "
          f"{len(words)} text-layer words, url={a.url} max_side={a.max_side} "
          f"{'rotate-retry' if a.rotate_retry else 'first-pass only'}")
    reads = []
    for fi, f in enumerate(faces):
        ring = GC.face_ring_px(f["cycle"], nodes, edges, page_h_pt, a.dpi, a.plot_scale)
        if len(ring) < 3:
            reads.append({"face": fi, "id": None, "printed": None, "area_pt": f["area"],
                          "error": "empty_ring"})
            continue
        label_words = words_in_ring_px(words, ring)
        face_img, box, label_img, label_box = choose_crop(
            img, ring, label_words=label_words)
        if face_img is None:
            reads.append({"face": fi, "id": None, "printed": None, "area_pt": f["area"],
                          "error": "empty_crop"})
            continue
        # Mask is on by default inside tight_face_crop; --no-mask re-crops without it.
        if a.no_mask:
            face_img, box = GC.tight_face_crop(img, ring, mask_outside=False)
        tag = f"face_{fi:03d}"
        import cv2
        cv2.imwrite(os.path.join(crop_dir, f"{tag}.png"), face_img)
        if label_img is not None:
            cv2.imwrite(os.path.join(crop_dir, f"{tag}_label.png"), label_img)
        line_ang = GC.longest_edge_angle_deg(ring)
        time.sleep(a.sleep)
        rec = read_one_crop(face_img, tag, a.url, a.max_side,
                            rotate_retry=a.rotate_retry, line_angle=line_ang,
                            sleep_s=a.sleep)
        # When a text-layer label chip exists, read it too. Prefer a chip
        # whose VLM id agrees with a token on the chip; otherwise keep the
        # better-scoring read (so a weak face crop can still be rescued).
        if label_img is not None:
            time.sleep(a.sleep)
            rec_l = read_one_crop(label_img, tag + "_label", a.url, a.max_side,
                                  rotate_retry=a.rotate_retry, line_angle=line_ang,
                                  sleep_s=a.sleep)
            tok = set()
            for w in label_words:
                n = AA.normalize_lot_id(w.get("text"))
                if n:
                    tok.add(n)
            agree = rec_l.get("lot") in tok
            if agree or score_lot_read(rec_l) > score_lot_read(rec):
                rec_l["from_label_chip"] = True
                rec_l["face_first"] = rec.get("first")
                rec_l["agrees_with_text_layer"] = agree
                rec = rec_l
        row = {
            "face": fi,
            "id": rec.get("lot"),
            "printed": rec.get("printed"),
            "units": rec.get("units"),
            "area_pt": f["area"],
            "box_px": list(box) if box else None,
            "label_box_px": list(label_box) if label_box else None,
            "n_label_words": len(label_words),
            "from_label_chip": bool(rec.get("from_label_chip")),
            "rotate_tag": rec.get("tag"),
            "first": rec.get("first"),
            "raw": rec.get("raw"),
        }
        reads.append(row)
        print(f"  face {fi:2d}  area_pt={f['area']:.1f}  "
              f"id={row['id']!s:10}  printed={row['printed']}  "
              f"tag={row['rotate_tag']}  "
              f"first={row['first'].get('lot') if row['first'] else None}  "
              f"label_words={len(label_words)}")

    report = {
        "pdf": os.path.abspath(a.pdf),
        "plan": os.path.abspath(a.plan),
        "page": a.page,
        "dpi": a.dpi,
        "plot_scale": a.plot_scale,
        "max_side": a.max_side,
        "rotate_retry": a.rotate_retry,
        "n_faces": len(faces),
        "meta": meta,
        "reads": reads,
    }
    if a.golden:
        report["score"] = score_against_golden(reads, a.golden)
        sc = report["score"]
        print(f"\n  lot-ID recall {sc['id_recall']}  "
              f"({len(sc['hit'])}/{sc['n_golden']})  miss={sc['miss']}  "
              f"extra={sc['extra']}  printed-area agree {sc['printed_area_agree']}")
        print(f"  (native per-face IDs; Hungarian not used for identity)")
        if sc.get("golden_status"):
            print(f"  golden status: {sc['golden_status']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
