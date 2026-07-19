#!/usr/bin/env python3
"""runpod_batch.py — self-contained corpus batch reader for RunPod.

Downloads PDFs from the Surrey PLR URLs (manifest has them), reads
lot+area pairs with the local 32B server, and writes goldens + manifest
updates. Runs entirely on the pod — no rsync needed.

    python runpod_batch.py --corpus /root/corpus --out-dir /root/goldens
"""
import argparse, json, os, re, sys, time, urllib.request
from pathlib import Path
from collections import defaultdict

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_KEY = "REDACTED-REVOKED-NVAPI-KEY"

LOT_AREA_PROMPT = """This is a subdivision plan page. List every proposed LOT
you can see with its printed area. Return ONLY a JSON array; each item
{"lot":<integer>,"area_m2":<number>}. Read the lot number (large integer
printed inside each parcel) and the area (horizontal text like '930.0 m2'
or '0.132 ha' beneath or near the lot number). If the area is in hectares,
convert to m2 (× 10000). Omit unreadable lots. Do NOT include road widths,
dimensions, parks, adjacent-plan parcels, or lots without printed areas.
No prose, no fence."""

LOT_COUNT_PROMPT = """Look at this subdivision plan page. Count ONLY the
NUMBERED LOTS that have BOTH a lot number AND a printed area (in m2 or ha)
inside the SUBJECT subdivision boundary. Do NOT count: "FUT LOT"/"FUTURE
LOT" (no area), adjacent/reference parcels from OTHER plans, road
right-of-way, parks, remainder parcels, or any lot without a printed area.
Reply with ONLY an integer count."""


def vlm_local(image_b64, question, url, max_tokens=2000, timeout=120):
    """Send to local llama.cpp server."""
    # First get the model ID from the server
    model_id = getattr(vlm_local, "_model_id", None)
    if not model_id:
        try:
            req0 = urllib.request.Request(url.rstrip("/")+"/v1/models")
            with urllib.request.urlopen(req0, timeout=10) as r:
                model_id = json.load(r)["data"][0]["id"]
            vlm_local._model_id = model_id
        except Exception:
            model_id = "local"
    payload = json.dumps({"model": model_id, "temperature": 0,
        "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}]}]}).encode()
    req = urllib.request.Request(url.rstrip("/")+"/v1/chat/completions", payload,
        {"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def encode_page(pdf_path, page_idx, dpi=200, max_side=1600):
    import fitz, io, base64
    from PIL import Image
    doc = fitz.open(pdf_path)
    if page_idx >= len(doc):
        return None
    pix = doc[page_idx].get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width*s), round(img.height*s)), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def download_pdf(url, dest):
    if os.path.exists(dest):
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) < 1000:
            return False
        with open(dest, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"    download fail: {e}")
        return False


def read_page(pdf_path, page_idx, vlm_url, max_side=1600):
    b64 = encode_page(pdf_path, page_idx, max_side=max_side)
    if not b64:
        return [], 0
    # lot+area
    try:
        ans = vlm_local(b64, LOT_AREA_PROMPT, vlm_url, max_tokens=3000, timeout=120)
    except Exception as e:
        print(f"    read error: {e}")
        return [], 0
    lots = []
    m = re.search(r'\[.*\]', ans, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            for it in arr:
                lot, area = it.get("lot"), it.get("area_m2")
                if lot is not None and area is not None:
                    if isinstance(lot, str): lot = int(re.search(r'\d+', lot).group())
                    if isinstance(area, str): area = float(re.search(r'[\d.]+', area).group())
                    if 1 <= lot <= 200 and 50 <= area <= 100000:
                        lots.append({"lot": int(lot), "area_m2": float(area)})
        except: pass
    # lot count
    count = 0
    try:
        ans2 = vlm_local(b64, LOT_COUNT_PROMPT, vlm_url, max_tokens=10, timeout=60)
        m2 = re.search(r'\d+', ans2)
        count = int(m2.group()) if m2 else 0
    except: pass
    return lots, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest.json path")
    ap.add_argument("--pdf-dir", required=True, help="where to download PDFs")
    ap.add_argument("--out-dir", required=True, help="where to write goldens")
    ap.add_argument("--vlm-url", default="http://localhost:8080")
    ap.add_argument("--year", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-side", type=int, default=1600)
    a = ap.parse_args()

    m = json.loads(Path(a.manifest).read_text())
    os.makedirs(a.pdf_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    apps = []
    for k in sorted(m):
        v = m[k]
        if v.get("status") != "fetched" or not v.get("site_pages"):
            continue
        match = re.fullmatch(r"(79\d{2})-(\d{4})-00", k)
        if not match: continue
        yr = match.group(1)
        if a.year and yr != a.year: continue
        site = [p for p in v["site_pages"] if p != 0]
        if not site: continue
        golden_path = os.path.join(a.out_dir, f"plr_{k}.printed_areas.json")
        if a.skip_existing and os.path.exists(golden_path): continue
        apps.append((k, site, v.get("url"), golden_path))

    print(f"apps to read: {len(apps)}")
    n_goldens = 0
    for i, (app, pages, url, golden_path) in enumerate(apps):
        pdf_path = os.path.join(a.pdf_dir, f"PLR_{app}.pdf")
        print(f"[{i+1}/{len(apps)}] {app}: pages {pages}")
        if not download_pdf(url, pdf_path):
            print(f"  download failed, skip")
            continue
        all_lots = []
        page_counts = {}
        for pg in pages:
            lots, count = read_page(pdf_path, pg, a.vlm_url, max_side=a.max_side)
            page_counts[str(pg)] = count
            if lots:
                print(f"  p{pg}: {len(lots)} lots, count={count}")
                all_lots.extend(lots)
            else:
                print(f"  p{pg}: 0 lots, count={count}")
            time.sleep(0.3)
        if not all_lots:
            print(f"  no lots, skip golden")
            continue
        by_lot = defaultdict(list)
        for l in all_lots:
            by_lot[l["lot"]].append(l["area_m2"])
        golden_lots = [{"id": f"LOT {lot}", "area": sorted(by_lot[lot])[len(by_lot[lot])//2]}
                       for lot in sorted(by_lot)]
        golden = {"parcels": golden_lots, "_provenance": {
            "source": f"PLR_{app}.pdf",
            "reader": "Qwen2.5-VL-32B Q4_K_M on RunPod A100",
            "protocol": "single list prompt per page",
            "page_lot_counts": page_counts, "n_lots": len(golden_lots)}}
        Path(golden_path).write_text(json.dumps(golden, indent=1))
        n_goldens += 1
        print(f"  -> {golden_path} ({len(golden_lots)} lots)")
        # update manifest
        v = m[app]
        val = v.get("plan_number_validation", {})
        for pg_str, count in page_counts.items():
            if pg_str in val:
                val[pg_str]["sheet_lot_count"] = count
        v["plan_number_validation"] = val
        Path(a.manifest).write_text(json.dumps(m, indent=1))
    print(f"\n=== {n_goldens} goldens written to {a.out_dir} ===")


if __name__ == "__main__":
    main()
