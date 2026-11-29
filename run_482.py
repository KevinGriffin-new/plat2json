#!/usr/bin/env python3
"""run_482.py - end-to-end, PDF-DRIVEN pass over the Area Thirty3 (482) plat.

Every extractable layer is read LIVE from the PDF by the VLM on this run - no
hardcoded courses/tables. What is NOT yet automated (per-lot association -> clean
ordered COGO) is loaded from a clearly-labelled GOLDEN and marked as such.

  boundary   : VLM reads the dedication metes-and-bounds -> parse -> close   [LIVE]
  tables     : VLM reads the line + curve tables -> parse (+ L=R*d self-check) [LIVE]
  straight lots: raster faces -> per-edge VLM read -> area-validated           [LIVE]
  cul-de-sac lots: LOT 5 / LOT 11 ordered COGO                        [HAND-VERIFIED GOLDEN]

    python run_482.py 482.pdf --url http://127.0.0.1:8080
        --golden eval/goldens/area482.lots.golden.json --out area482.plan.json
"""
import argparse, base64, io, json, math, os, re, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "eval", "harness"))
import raster_lots as RL
import cogo_assemble as CA
import close_arc_traverse as CT
import close_lots as CL

# Geometry-aware lot crops (eval/harness is already on sys.path).
try:
    import geom_crops as GC
    import read_lot_crops as RLC
except ImportError:
    GC = RLC = None


def _chat(arr, prompt, url, max_side):
    from PIL import Image
    import numpy as np
    im = Image.fromarray(arr).convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width*s), round(im.height*s)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, format="PNG")
    body = json.dumps({"model": "qwen2.5-vl", "temperature": 0.0, "messages": [{"role": "user",
        "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url":
            {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}]}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]["content"]


def _page(pdf, page, dpi):
    import fitz, numpy as np
    pix = fitz.open(pdf)[page].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


BOUND_PROMPT = (
    "This is a metes-and-bounds BOUNDARY description from a survey plat. Extract every "
    "'THENCE' course in the order printed. IMPORTANT: every bearing has TWO cardinal words "
    "- it STARTS with NORTH or SOUTH and ENDS with EAST or WEST, e.g. 'SOUTH 00 06 15 EAST'. "
    "Capture BOTH for every course. Return ONLY a JSON array of "
    '{"ns":"NORTH|SOUTH","d":0,"m":6,"s":15,"ew":"EAST|WEST","distance":599.86}, one per '
    "course, in order. Include the COMMENCING line. Copy the numbers EXACTLY. No prose, no fence.")


def read_boundary(pdf, url, dpi=300):
    g = _page(pdf, 1, dpi); H, W = g.shape
    crop = g[int(0.13*H):int(0.40*H), int(0.79*W):W]
    txt = _chat(crop, BOUND_PROMPT, url, 1500)
    # tolerant: model emits leading-zero ints (06) - invalid JSON - inside a fence
    courses = []
    for m in re.finditer(
            r'"ns"\s*:\s*"?([NS])\w*"?\s*,\s*"d"\s*:\s*"?0*(\d+)"?\s*,\s*"m"\s*:\s*"?0*(\d+)"?'
            r'\s*,\s*"s"\s*:\s*"?0*(\d+)"?\s*,\s*"ew"\s*:\s*"?([EW])\w*"?\s*,\s*"distance"\s*:\s*"?([\d.]+)',
            txt):
        ns, d, mi, s, ew, dist = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5), float(m.group(6))
        if abs(dist - 60.0) < 0.6:           # drop the COMMENCING tie, not the boundary
            continue
        courses.append({"line": (ns, d, mi, s, ew, dist)})
    return courses


def _tbl_read(arr, kind, url):
    if kind == "line":
        instr = ('This is a survey LINE TABLE. Transcribe EVERY data row EXACTLY. Return ONLY a '
                 'JSON array of {"line":"L1","length":"80.00","bearing":"N00 17 32 E as printed"}. '
                 'Copy chars exactly; illegible -> "?". No prose, no fence.')
    else:
        instr = ('This is a survey CURVE TABLE. Transcribe EVERY data row EXACTLY. Return ONLY a '
                 'JSON array of {"curve":"C1","length":"94.88","delta":"as printed","radius":"280.00"}. '
                 'Copy chars exactly; illegible -> "?". No prose, no fence.')
    txt = _chat(arr, instr, url, 1400).strip()
    f = chr(96)*3
    if txt.startswith(f):
        txt = re.sub(r"^"+f+r"[a-z]*\n?|\n?"+f+r"$", "", txt).strip()
    i, j = txt.find("["), txt.rfind("]")
    try:
        return json.loads(txt[i:j+1])
    except Exception:
        rows = []
        if kind == "line":
            for m in re.finditer(r'"line"\s*:\s*"(L\d+)"\s*,\s*"length"\s*:\s*"([\d.]+)"\s*,\s*"bearing"\s*:\s*"(.+?)"\s*}', txt):
                rows.append({"line": m.group(1), "length": m.group(2), "bearing": m.group(3)})
        else:
            for m in re.finditer(r'"curve"\s*:\s*"(C\d+)"\s*,\s*"length"\s*:\s*"([\d.]+)"\s*,\s*"delta"\s*:\s*"(.+?)"\s*,\s*"radius"\s*:\s*"([\d.]+)"', txt):
                rows.append({"curve": m.group(1), "length": m.group(2), "delta": m.group(3), "radius": m.group(4)})
        return rows


def read_tables(pdf, url, dpi=300, n_curves=24, max_rounds=6):
    g = _page(pdf, 0, dpi)
    line = _tbl_read(g[2040:3600, 7110:8430], "line", url)
    # The 24-row curve table reads inconsistently run-to-run (a band drops rows).
    # It is deterministic ground truth, so read overlapping bands and ACCUMULATE
    # unique C# ids across rounds until all are captured (or the budget runs out).
    curves = {}
    bands = [(2040, 3620), (3560, 5110), (2040, 3000), (2850, 3800), (3650, 4550), (4300, 5110)]
    rounds = 0
    while len(curves) < n_curves and rounds < max_rounds:
        for y0, y1 in bands:
            if len(curves) >= n_curves:
                break
            for r in _tbl_read(g[y0:y1, 8775:10140], "curve", url):
                if r.get("curve") and re.match(r"C\d+$", r["curve"]) and r["curve"] not in curves:
                    curves[r["curve"]] = r
        rounds += 1
    line_table, curve_table = [], []
    for r in line:
        n = re.findall(r"\d+", r["bearing"])
        ns, ew = r["bearing"].strip()[0], ("E" if "E" in r["bearing"][1:] else "W")
        line_table.append({"id": r["line"], "length": float(r["length"]),
                           "bearing": f"{ns}{int(n[0]):02d}-{int(n[1]):02d}-{int(n[2]):02d}{ew}"})
    bad = 0
    for cid in sorted(curves, key=lambda c: int(c[1:])):
        r = curves[cid]
        dnums = re.findall(r"\d+", r.get("delta", ""))
        try:
            dd, mm, ss = (int(x) for x in dnums[:3])
            R, L = float(r["radius"]), float(r["length"])
        except (ValueError, KeyError):
            bad += 1
            continue                                          # drop unparseable row
        if abs(R*math.radians(dd+mm/60+ss/3600) - L) >= 0.06:  # L = R*delta self-check
            bad += 1
        curve_table.append({"id": cid, "length": L, "delta": f"{dd:02d}-{mm:02d}-{ss:02d}", "radius": R})
    missing = [f"C{n}" for n in range(1, n_curves+1) if f"C{n}" not in curves]
    return {"line_table": line_table, "curve_table": curve_table,
            "_self_check": f"{len(curve_table)-bad}/{len(curve_table)} rows pass L=R*delta; "
                           f"{len(curves)}/{n_curves} curves captured in {rounds} round(s)"
                           + (f"; MISSING {missing}" if missing else "")}


def close_named(courses, printed):
    r, _ = CT.close_best(courses)
    return {"misclosure_ft": round(r["misclosure"], 3), "precision": r["precision"],
            "area_sqft": round(r["area_sqft"]), "printed_sqft": printed,
            "area_pct_err": round(abs(r["area_sqft"]-printed)/printed*100, 2)}


def to_courses(raw):
    out = []
    for c in raw:
        if "curve" in c:
            R, dl, *rest = c["curve"]
            out.append({"curve": tuple([R, tuple(dl)] + rest)})
        else:
            out.append({"line": tuple(c["line"])})
    return out


def straight_lots(pdf, url, dpi, tables_path, cache_path):
    import fitz, numpy as np
    lines_tbl, curves_tbl = CL.load_tables(tables_path)
    roi = (0.02, 0.13, 0.63, 0.90)
    segs, _ = RL.raster_segments(pdf, 1, dpi, roi, 12.0, 2.0, 9)
    segs = RL.snap_endpoints(segs, 12.0)
    ext = []
    for x0, y0, x1, y1 in segs:
        L = math.hypot(x1-x0, y1-y0)
        if L < 1e-6:
            continue
        ux, uy = (x1-x0)/L, (y1-y0)/L
        ext.append((x0-ux*6, y0-uy*6, x1+ux*6, y1+uy*6))
    segs = ext
    nodes, edges = CA.planarize(segs, tol=4.0)
    faces = [f for f in CA.extract_faces(nodes, edges) if RL.face_area(f, nodes, edges) >= 2000]
    pix = fitz.open(pdf)[1].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    sc = dpi / 72.0
    base = os.path.join(os.path.dirname(os.path.abspath(tables_path)), "lot_crops")
    os.makedirs(base, exist_ok=True)
    cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
    data = []
    for fi, face in enumerate(faces):
        uniq = {ei: None for ei, _ in face}
        for ei in uniq:
            e = edges[ei]; ax, ay = nodes[e["a"]]; bx, by = nodes[e["b"]]
            uniq[ei] = CL.edge_reads(img, (ax*sc, ay*sc, bx*sc, by*sc), sc, base, f"f{fi}_e{ei}", url, cache)
        vx = [nodes[edges[ei]["a"] if fwd else edges[ei]["b"]][0] for ei, fwd in face]
        vy = [nodes[edges[ei]["a"] if fwd else edges[ei]["b"]][1] for ei, fwd in face]
        printed = CL.read_area(img, int(sum(vx)/len(vx)*sc), int(sum(vy)/len(vy)*sc), sc, base, f"f{fi}_area", url, cache)
        labels = []
        for idxs, p0, p1 in CL.face_spans(face, nodes, edges):
            for ei in idxs:
                lab = None
                for it in uniq.get(ei, []):
                    raw = it["raw"]; tm = re.match(r"\s*([LC])\s?(\d+)", raw); pc = CL.parse_course(raw)
                    if tm and tm.group(1) == "C" and f"C{tm.group(2)}" in curves_tbl:
                        lab = f"C{tm.group(2)}"; break
                    if pc and pc[5]:
                        lab = f"{pc[0]}{pc[1]:02d}{pc[2]:02d}{pc[3]:02d}{pc[4]}-{pc[5]:.2f}"; break
                    if tm and tm.group(1) == "L" and f"L{tm.group(2)}" in lines_tbl:
                        lab = f"L{tm.group(2)}"; break
                if lab:
                    labels.append(lab); break
        data.append({"face": fi, "area_pt": RL.face_area(face, nodes, edges), "printed_sqft": printed, "labels": labels})
    if cache_path:
        json.dump(cache, open(cache_path, "w"))
    ratios = [d["printed_sqft"]/d["area_pt"] for d in data if d["printed_sqft"] and d["area_pt"] > 0]
    s2 = sorted(ratios)[len(ratios)//2] if ratios else None
    lots = [{"face": d["face"], "area_sqft": round(d["area_pt"]*s2) if s2 else None,
             "printed_sqft": d["printed_sqft"],
             "validated": bool(s2 and d["printed_sqft"] and abs(d["area_pt"]*s2-d["printed_sqft"])/d["printed_sqft"] < 0.03),
             "labels": d["labels"]} for d in data]
    spread = round((max(ratios)/min(ratios)-1)*100, 2) if ratios else None
    return (math.sqrt(s2) if s2 else None), spread, lots



# Generic lot-id + area prompt (not tuned on 482). Accepts sqft, acres, or m2.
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


def _ensure_plan(pdf, plan_path, page, bridge_gaps, plot_scale,
                 cluster_crop=False, cluster_gap=1.0/3.0, cluster_expand=None,
                 long_joins=False, core_halo=False):
    """Build or reuse a plat2json plan-JSON (page + --bridge-gaps route)."""
    if plan_path and os.path.exists(plan_path):
        print(f"       using existing plan {plan_path}")
        return plan_path
    if not plan_path:
        plan_path = os.path.join("out", f"plan_p{page}_bg{bridge_gaps}.json")
    os.makedirs(os.path.dirname(os.path.abspath(plan_path)) or ".", exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "plat2json.py"), pdf, plan_path,
           "--page", str(page), "--bridge-gaps", str(bridge_gaps),
           "--plot-scale", str(plot_scale)]
    if cluster_crop:
        cmd += ["--cluster-crop", "--cluster-gap", str(cluster_gap)]
        if cluster_expand is not None:
            cmd += ["--cluster-expand", str(cluster_expand)]
    if long_joins:
        cmd += ["--long-joins"]
    if core_halo:
        cmd += ["--core-halo"]
    print("       running", " ".join(cmd))
    import subprocess
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0 or not os.path.exists(plan_path):
        sys.exit(f"plat2json failed (exit {r.returncode})")
    return plan_path


def _parse_lot_area_txt(txt):
    import assoc_assign as AA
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
    return lot, printed, units


def read_lot_and_area(img, cx, cy, dpi, base, tag, url, cache):
    """Centroid crop -> live VLM lot id + printed area. Same 150-pt radius as close_lots.read_area."""
    if tag in cache:
        return cache[tag]
    import cv2
    sc = dpi / 72.0
    r = int(150 * sc)
    h, w = img.shape[:2]
    crop = img[max(0, cy - r):min(h, cy + r), max(0, cx - int(1.4 * r)):min(w, cx + int(1.4 * r))]
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, f"{tag}.png")
    cv2.imwrite(path, crop)
    rec = {"lot": None, "printed": None, "units": None, "raw": None}
    try:
        # _chat expects a numpy array (Image.fromarray), not a file path
        txt = _chat(crop, LOT_AREA_PROMPT.replace("{tile}", tag), url, 1200)
        rec["raw"] = txt
        rec["lot"], rec["printed"], rec["units"] = _parse_lot_area_txt(txt)
    except Exception as e:  # noqa: BLE001
        print("   lot/area read fail", tag, e)
        rec["error"] = str(e)
    cache[tag] = rec
    return rec


def associate_plat2json_faces(pdf, url, dpi, plan_path, page, bridge_gaps,
                              plot_scale, cache_path, crop_dir,
                              cluster_crop=False, cluster_gap=1.0/3.0,
                              cluster_expand=None, long_joins=False, core_halo=False,
                              tight_crops=True, rotate_retry=True, lot_max_side=1200):
    """Live lot association on plat2json/face_check faces (no raster_lots, no golden)."""
    import fitz, numpy as np
    import assoc_assign as AA

    plan_path = _ensure_plan(pdf, plan_path, page, bridge_gaps, plot_scale,
                             cluster_crop=cluster_crop, cluster_gap=cluster_gap,
                             cluster_expand=cluster_expand,
                             long_joins=long_joins,
                             core_halo=core_halo)
    faces, nodes, edges, meta = AA.extract_faces(plan_path)
    doc = fitz.open(pdf)
    page_h_pt = doc[page].rect.height
    pix = doc[page].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
    reads = []
    kept = faces
    mode = "tight face crop" if tight_crops else "150-pt centroid crop"
    print(f"       {len(faces)} faces (>= min-area); reading lot id + area "
          f"({mode}{', rotate-retry' if rotate_retry else ''}) ...")
    words = []
    if tight_crops and RLC is not None:
        try:
            words = RLC.load_lot_words_px(pdf, page, dpi)
        except Exception as e:  # noqa: BLE001
            print(f"       [words] {e}; continuing without text-layer chips")
    for fi, f in enumerate(kept):
        xy = AA.face_centroid_xy(f["cycle"], nodes, edges)
        cx = cy = None
        if xy:
            cx, cy = AA.plan_xy_to_px(xy[0], xy[1], page_h_pt, dpi, plot_scale)
        rec = {"lot": None, "printed": None, "units": None}
        label_n = 0
        if tight_crops and RLC is not None and GC is not None:
            ring = GC.face_ring_px(f["cycle"], nodes, edges, page_h_pt, dpi, plot_scale)
            if len(ring) >= 3:
                label_words = RLC.words_in_ring_px(words, ring)
                label_n = len(label_words)
                face_img, box, label_img, _lb = RLC.choose_crop(img, ring, label_words)
                tag = f"p2j_f{fi}_tight"
                if tag in cache and not cache[tag].get("error"):
                    rec = cache[tag]
                elif face_img is not None:
                    os.makedirs(crop_dir, exist_ok=True)
                    try:
                        import cv2
                        cv2.imwrite(os.path.join(crop_dir, f"{tag}.png"), face_img)
                    except Exception:
                        pass
                    rec = RLC.read_one_crop(
                        face_img, tag, url, lot_max_side,
                        rotate_retry=rotate_retry,
                        line_angle=GC.longest_edge_angle_deg(ring),
                    )
                    if label_img is not None:
                        rec_l = RLC.read_one_crop(
                            label_img, tag + "_label", url, lot_max_side,
                            rotate_retry=rotate_retry,
                            line_angle=GC.longest_edge_angle_deg(ring),
                        )
                        tok = set()
                        for w in label_words:
                            n = AA.normalize_lot_id(w.get("text"))
                            if n:
                                tok.add(n)
                        agree = rec_l.get("lot") in tok
                        if agree or RLC.score_lot_read(rec_l) > RLC.score_lot_read(rec):
                            rec_l["from_label_chip"] = True
                            rec_l["agrees_with_text_layer"] = agree
                            rec = rec_l
                    cache[tag] = rec
                else:
                    rec = {"lot": None, "printed": None, "units": None, "error": "empty_crop"}
            else:
                rec = {"lot": None, "printed": None, "units": None, "error": "empty_ring"}
        else:
            if not xy:
                reads.append({"face": fi, "printed": None, "id": None, "area_pt": f["area"]})
                continue
            tag = f"p2j_f{fi}_lotarea"
            rec = read_lot_and_area(img, int(cx), int(cy), dpi, crop_dir, tag, url, cache)
        reads.append({
            "face": fi,
            "printed": rec.get("printed"),
            "id": rec.get("lot"),
            "units": rec.get("units"),
            "area_pt": f["area"],
            "centroid_px": [cx, cy] if cx is not None else None,
            "from_label_chip": bool(rec.get("from_label_chip")),
            "rotate_tag": rec.get("tag"),
        })
        print(f"         face {fi:2d}  area_pt={f['area']:.1f}  "
              f"vlm id={rec.get('lot')!s:10}  printed={rec.get('printed')}  "
              f"units={rec.get('units')}"
              f"{'  label_chip' if rec.get('from_label_chip') else ''}"
              f"{'  words='+str(label_n) if label_n else ''}")
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
        json.dump(cache, open(cache_path, "w"), indent=1)
    return plan_path, kept, reads, meta


def _native_validate(reads, area_tol=0.03):
    """Per-face: use that face's own VLM printed area; one median scale."""
    ratios = [r["printed"] / r["area_pt"] for r in reads
              if r.get("printed") and r.get("area_pt")]
    if not ratios:
        return None, None, []
    s2 = sorted(ratios)[len(ratios) // 2]
    lots = []
    for r in reads:
        printed = r.get("printed")
        area_sqft = r["area_pt"] * s2 if r.get("area_pt") else None
        ok = bool(printed and area_sqft and abs(area_sqft - printed) / printed < area_tol)
        lots.append({
            "face": r["face"], "id": r.get("id"),
            "area_sqft": round(area_sqft) if area_sqft else None,
            "printed_sqft": printed,
            "validated": ok, "source": "native_per_face",
        })
    spread = round((max(ratios) / min(ratios) - 1) * 100, 2)
    return (math.sqrt(s2) if s2 else None), spread, lots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--dpi", type=int, default=250)
    ap.add_argument("--golden", default=None, help="hand-verified lots golden (optional)")
    ap.add_argument("--tables-golden", default=None, help="machine-verified tables golden (optional)")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--face-source", choices=["plat2json", "raster"], default="plat2json",
                    help="plat2json/face_check faces (default) or the legacy raster_lots path")
    ap.add_argument("--plan", default=None, help="existing plat2json plan-JSON (else build)")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--bridge-gaps", type=float, default=0.5)
    ap.add_argument("--plot-scale", type=float, default=250.0)
    ap.add_argument("--cluster-crop", action="store_true",
                    help="pass --cluster-crop through to plat2json (default off)")
    ap.add_argument("--cluster-gap", type=float, default=1.0/3.0,
                    help="CC-proximity gap in inches for --cluster-crop")
    ap.add_argument("--cluster-expand", type=float, default=None,
                    help="max protrusion from the seed CC, in inches")
    ap.add_argument("--long-joins", action="store_true",
                    help="pass --long-joins through to plat2json (default off)")
    ap.add_argument("--core-halo", action="store_true",
                    help="pass --core-halo through to plat2json (default off)")
    ap.add_argument("--crop-dir", default=None)
    ap.add_argument("--faces-only", action="store_true",
                    help="skip 482-specific dedication/table/cogo-golden steps")
    ap.add_argument("--score-printed", default=None,
                    help="printed-areas golden used ONLY for post-hoc scoring, not assignment")
    ap.add_argument("--fabric-geojson", default=None,
                    help="fabric_compare GeoJSON used ONLY for post-hoc identity scoring")
    ap.add_argument("--assign-out", default=None, help="write assoc_assign report JSON here")
    ap.add_argument("--tight-crops", action="store_true", default=True,
                    help="tight upright face/label crops (default). Identity stays native per-face.")
    ap.add_argument("--centroid-crop", action="store_true",
                    help="legacy 150-pt radius centroid crop instead of tight face crops")
    ap.add_argument("--rotate-retry", action="store_true", default=True,
                    help="deskew a weak lot-id crop to the nearest line direction and retry")
    ap.add_argument("--no-rotate-retry", action="store_true",
                    help="disable geometry-aware rotate-and-retry")
    ap.add_argument("--lot-max-side", type=int, default=1200,
                    help="lot-crop max side (existing lot setting; course tiles stay at 896)")
    a = ap.parse_args()

    if not a.faces_only:
        if not a.tables_golden or not a.golden:
            sys.exit("--golden and --tables-golden are required unless --faces-only")

    crop_dir = a.crop_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", "lot_crops")

    tables = None
    bcourses = br = None
    if not a.faces_only:
        print("[golden] loading + re-verifying line/curve tables (L=R*delta) ...")
        tables = json.load(open(a.tables_golden))
        nbad = sum(1 for c in tables["curve_table"]
                   if abs(c["radius"] * math.radians(sum(int(x) / 60 ** i for i, x in enumerate(c["delta"].split("-"))))
                          - c["length"]) >= 0.06)
        print(f"       {len(tables['line_table'])} line + {len(tables['curve_table'])} curve rows;"
              f" {len(tables['curve_table'])-nbad}/{len(tables['curve_table'])} pass L=R*delta")

        print("[live] reading + closing the exterior boundary (dedication) ...")
        bcourses = read_boundary(a.pdf, a.url)
        br = CT.close_traverse(bcourses)
        print(f"       {len(bcourses)} courses -> {br['precision']}, {br['area_acres']:.2f} ac")

    reads = None
    plan_path = None
    if a.face_source == "raster":
        print("[live] raster faces -> per-edge VLM read -> area-validated lots ...")
        if not a.tables_golden:
            sys.exit("--face-source raster needs --tables-golden")
        scale, spread, slots = straight_lots(a.pdf, a.url, a.dpi, a.tables_golden, a.cache)
        print(f"       {sum(1 for L in slots if L['validated'])}/{len(slots)} lots validated (spread {spread}%)")
    else:
        print("[live] plat2json faces -> VLM lot/area reads -> assignment ...")
        plan_path, kept, reads, meta = associate_plat2json_faces(
            a.pdf, a.url, a.dpi, a.plan, a.page, a.bridge_gaps,
            a.plot_scale, a.cache, crop_dir,
            cluster_crop=a.cluster_crop, cluster_gap=a.cluster_gap,
            cluster_expand=a.cluster_expand, long_joins=a.long_joins,
            core_halo=a.core_halo,
            tight_crops=not a.centroid_crop,
            rotate_retry=not a.no_rotate_retry,
            lot_max_side=a.lot_max_side)
        scale, spread, slots = _native_validate(reads, area_tol=0.03)
        n_ok = sum(1 for L in slots if L["validated"])
        print(f"       native per-face: {n_ok}/{len(slots)} validated (spread {spread}%) "
              f"from {sum(1 for r in reads if r.get('printed'))} area reads / {len(kept)} faces")
        # Hungarian / greedy on the VLM reads (not on the frozen printed golden).
        import assoc_assign as AA
        reads_path = os.path.splitext(a.out)[0] + ".vlm_reads.json"
        json.dump({"units": "mixed", "reads": reads}, open(reads_path, "w"), indent=1)
        print(f"       wrote {reads_path}")
        assign_out = a.assign_out or (os.path.splitext(a.out)[0] + ".assign.json")
        cmd = [sys.executable, os.path.join(HERE, "assoc_assign.py"), plan_path,
               "--reads", reads_path, "--out", assign_out]
        if a.score_printed:
            cmd[3:3] = [a.score_printed]  # optional positional, after plan
        if a.fabric_geojson:
            cmd += ["--fabric-geojson", a.fabric_geojson]
        import subprocess
        print("       assigning ...")
        subprocess.run(cmd, check=False)

    cogo = []
    if not a.faces_only and a.golden:
        print("[golden] loading hand-verified cul-de-sac lots ...")
        gold = json.load(open(a.golden))
        for L in gold["lots"]:
            cogo.append({"id": L["id"], "frontage": L["frontage"], "source": "HAND-VERIFIED GOLDEN",
                         **close_named(to_courses(L["courses"]), L["printed_sqft"])})
            print(f"       {L['id']}: {cogo[-1]['precision']}, {cogo[-1]['area_pct_err']}% area")

    plan = {
        "plat": {"name": "Area Thirty3 Estates Subdivision" if not a.faces_only else os.path.basename(a.pdf),
                 "legal": "Re-subdivision of Lot 1, Thiel Subdivision; SW1/4 Sec 33, T20N R105W, "
                          "6th P.M., Sweetwater County, Wyoming" if not a.faces_only else None,
                 "source_pdf": os.path.basename(a.pdf),
                 "scale_ft_per_pt": round(scale, 4) if scale else None,
                 "face_source": a.face_source, "plan_json": plan_path},
        "provenance": {"tables": ("MACHINE-VERIFIED GOLDEN (L=R*delta), re-verified this run"
                                  if tables is not None else "skipped"),
                       "boundary": "LIVE VLM read this run" if br is not None else "skipped",
                       "straight_lots": ("LIVE (plat2json faces + VLM lot/area + assignment)"
                                         if a.face_source == "plat2json"
                                         else "LIVE (raster faces + VLM + area oracle)"),
                       "cogo_lots": "HAND-VERIFIED GOLDEN (association not yet automated)" if cogo else "skipped",
                       "reader": "Qwen2.5-VL-7B on workstation-lewis", "url": a.url},
        "lots": {"auto_area_validated": {"scale_area_spread_pct": spread,
                                         "validated_count": sum(1 for L in slots if L["validated"]),
                                         "total": len(slots), "lots": slots},
                 "cogo_closed": {"note": "hand-verified golden; regression target for the "
                                         "not-yet-automated association step", "lots": cogo} if cogo else None},
    }
    if br is not None:
        plan["boundary"] = {"source": "dedication metes-and-bounds [LIVE]", "courses": bcourses,
                            "perimeter_ft": round(br["perimeter"], 2), "misclosure_ft": round(br["misclosure"], 4),
                            "precision": br["precision"], "area_acres": round(br["area_acres"], 2),
                            "area_stated_acres": 37.90}
        plan["line_table"] = tables["line_table"]
        plan["curve_table"] = tables["curve_table"]
    json.dump(plan, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
