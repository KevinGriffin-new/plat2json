#!/usr/bin/env python3
"""PaddleOCR (CPU, isolated venv) on geometry-deskewed label chips.

Vector-text PDFs keep the existing text-layer path; this prototype is for
image-only / scanned sheets and for rasterised-vector proxies. Compare to
VLM reads with exact-string scoring.

    # isolated venv only, never system-wide
    python chip_ocr.py --chips-dir data-dev/vlm-crops/epp27233_lot_crops_v2 \\
        --out ocr_reads.json

    python chip_ocr.py --readplan eval/harness/_sources/<slug>/_readplan.json \\
        --deskew --out <slug>_ocr.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_crops as GC
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# Keep this import optional so the module can be collected without the venv.
def load_ocr(lang="en"):
    from paddleocr import PaddleOCR
    # PaddleOCR 2.x and 3.x take slightly different kwargs.
    # oneDNN + PIR failed on the box CPU. device=cpu + enable_mkldnn=False works.
    kwargs_list = [
        dict(device="cpu", lang=lang, enable_mkldnn=False),
        dict(use_textline_orientation=True, lang=lang, device="cpu"),
        dict(use_angle_cls=True, lang=lang, use_gpu=False, enable_mkldnn=False),
        dict(lang=lang),
    ]
    last = None
    for kw in kwargs_list:
        try:
            return PaddleOCR(**kw)
        except TypeError as e:
            last = e
            continue
    raise last


def _as_rgb(image):
    """PaddleX unwarping expects HxWx3; a gray chip has no channel axis."""
    import numpy as np
    from PIL import Image
    if isinstance(image, str):
        im = Image.open(image).convert("RGB")
        return np.asarray(im)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


def run_ocr(ocr, image):
    """Return a list of {text, conf, box} from a numpy array or path."""
    image = _as_rgb(image)
    raw = None
    if hasattr(ocr, "predict"):
        try:
            raw = ocr.predict(image)
        except Exception as e:
            raw = None
            _predict_err = e  # noqa: F841
    if raw is None:
        raw = ocr.predict(image) if hasattr(ocr, "predict") else ocr.ocr(image)
    items = []

    def _add(text, conf, box=None):
        if not text:
            return
        items.append({"text": str(text).strip(), "conf": float(conf or 0.0), "box": box})

    # Normalise a few layout versions.
    if raw is None:
        return items
    # 3.x predict: list of dicts with rec_texts / rec_scores
    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "rec_texts" in raw[0]:
        for page in raw:
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or [None] * len(texts)
            for t, s in zip(texts, scores):
                _add(t, s)
        return items
    # 2.x: raw[0] is list of [box, (text, conf)]
    pages = raw
    if pages and pages[0] and isinstance(pages[0], list):
        for line in pages[0]:
            if not line:
                continue
            if isinstance(line, (list, tuple)) and len(line) >= 2:
                box, payload = line[0], line[1]
                if isinstance(payload, (list, tuple)):
                    _add(payload[0], payload[1] if len(payload) > 1 else 0.0, box)
                else:
                    _add(payload, 0.0, box)
        return items
    # already a list of strings
    if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        for t in raw:
            _add(t, 0.0)
    return items



def _normalize_lot_id(raw):
    """Local copy of assoc_assign.normalize_lot_id (no scipy needed in the OCR venv)."""
    if raw is None:
        return None
    s = str(raw).strip().upper().replace("_", " ")
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or s in {"NULL", "NONE", "N A", "NA"}:
        return None
    m = re.match(r"(?:LOT\s*)?(\d+)$", s)
    if m:
        return f"LOT {int(m.group(1))}"
    m = re.match(r"(TRACT|PARCEL|BLOCK|RESERVE)\s+([A-Z0-9]+)$", s)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return s

def parse_lotish(texts):
    """Best-effort lot id + printed area from OCR strings (exact tokens)."""
    import re as _re
    lot = None
    printed = None
    joined = " ".join(texts)
    # Prefer an explicit LOT/TRACT token; otherwise a bare integer.
    m = _re.search(r"\b(LOT|TRACT|PARCEL|BLOCK)\s*([A-Z0-9]+)\b", joined, _re.I)
    if m:
        lot = _normalize_lot_id(m.group(0))
    if lot is None:
        for t in texts:
            n = _normalize_lot_id(t)
            if n:
                lot = n
                break
    m = _re.search(r"([\d,.]+)\s*(sq\.?\s*ft|acres|m2|m\u00b2)", joined, _re.I)
    if m:
        printed = float(m.group(1).replace(",", ""))
    return lot, printed


def ocr_chip_file(ocr, path, deskew_angle=None):
    import numpy as np
    from PIL import Image
    arr = np.asarray(Image.open(path).convert("L"))
    variants = [("orig", arr)]
    if deskew_angle is not None:
        for tag, im in GC.rotation_variants(arr, deskew_angle):
            if tag != "orig":
                variants.append((tag, im))
    best, best_tag, best_n = [], "orig", -1
    traces = []
    for tag, im in variants:
        items = run_ocr(ocr, im)
        traces.append({"tag": tag, "n": len(items),
                       "texts": [it["text"] for it in items]})
        # Prefer a variant that yields a format-valid bearing/distance or a lot token.
        score = 0
        for it in items:
            if GC.validate_bearing(it["text"]) or GC.validate_distance(it["text"]) or GC.validate_curve(it["text"]):
                score += 2
            if GC.LOT_TEXT_RE.search(it["text"] or ""):
                score += 2
            if it["text"]:
                score += 1
        if score > best_n:
            best, best_tag, best_n = items, tag, score
        # If the original already has a valid format hit, don't burn CPU on
        # every rotation unless it was empty.
        if tag == "orig" and score >= 2:
            break
    return {"path": os.path.abspath(path), "tag": best_tag, "items": best,
            "trace": traces}


def iter_chip_paths(chips_dir):
    for name in sorted(os.listdir(chips_dir)):
        if not name.startswith(".") and name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            yield os.path.join(chips_dir, name)


def tiles_from_readplan(path):
    plan = json.load(open(path, encoding="utf-8"))
    tiles = plan.get("tiles") or []
    out = []
    for t in tiles:
        if isinstance(t, dict):
            out.append((t["path"], t))
        else:
            out.append((t, None))
    return plan, out


def line_angle_for_tile(tile, plan):
    if not tile or not isinstance(tile, dict):
        return None
    box = tile.get("box_on_page")
    geom_path = plan.get("plat2json")
    if not box or not geom_path or not os.path.exists(geom_path):
        return None
    try:
        import fitz
        geom = json.load(open(geom_path, encoding="utf-8"))
        page = plan.get("page", 0)
        dpi = plan.get("dpi", 300)
        scale = plan.get("scale", 250.0)
        h_pt = fitz.open(plan["input"])[page].rect.height
        segs = GC.segs_in_rect(geom.get("lines") or [], box, h_pt, dpi, scale)
        return GC.dominant_line_angle_deg(segs)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips-dir", default=None)
    ap.add_argument("--readplan", default=None,
                    help="deskew and OCR each course tile in a _readplan.json")
    ap.add_argument("--deskew", action="store_true",
                    help="also try geometry-deskewed (+/-90/180) variants when the first pass is weak")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    print("loading PaddleOCR (CPU)…")
    ocr = load_ocr(a.lang)
    results = []
    if a.chips_dir:
        paths = list(iter_chip_paths(a.chips_dir))
        if a.limit:
            paths = paths[:a.limit]
        print(f"{len(paths)} chips in {a.chips_dir}")
        for i, pth in enumerate(paths, 1):
            rec = ocr_chip_file(ocr, pth, deskew_angle=0.0 if a.deskew else None)
            texts = [it["text"] for it in rec["items"]]
            lot, printed = parse_lotish(texts)
            rec.update({"lot": lot, "printed": printed, "texts": texts})
            results.append(rec)
            print(f"  [{i}/{len(paths)}] {os.path.basename(pth)} -> {texts[:6]}  lot={lot}")
    elif a.readplan:
        plan, tiles = tiles_from_readplan(a.readplan)
        if a.limit:
            tiles = tiles[:a.limit]
        print(f"{len(tiles)} tiles from {a.readplan}")
        for i, (pth, tile) in enumerate(tiles, 1):
            ang = line_angle_for_tile(tile, plan) if a.deskew else None
            rec = ocr_chip_file(ocr, pth, deskew_angle=ang)
            texts = [it["text"] for it in rec["items"]]
            rec.update({"tile": os.path.basename(pth), "texts": texts})
            # Promote format-valid tokens to the same schema vlm_read uses.
            labels = []
            for it in rec["items"]:
                raw = it["text"]
                if GC.validate_bearing(raw):
                    labels.append({"raw": raw, "kind": "bearing", "source": "paddleocr"})
                elif GC.validate_distance(raw):
                    labels.append({"raw": raw, "kind": "distance", "source": "paddleocr"})
                elif GC.validate_curve(raw):
                    labels.append({"raw": raw, "kind": "curve", "source": "paddleocr"})
            rec["labels"] = labels
            results.append(rec)
            print(f"  [{i}/{len(tiles)}] {os.path.basename(pth)} +{len(labels)}  {texts[:6]}")
    else:
        sys.exit("pass --chips-dir or --readplan")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump({"n": len(results), "results": results}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
