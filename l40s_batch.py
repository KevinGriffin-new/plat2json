#!/usr/bin/env python3
"""l40s_batch.py — corpus-wide lot/area read via hosted VL endpoint.

Sweeps every fetched Surrey PLR report with site-plan pages, renders each
site page, asks the VL model for lot numbers + areas, and banks per-app
printed-areas goldens. The 397B resists the list-prompt hallucination that
forced the grid single-answer protocol on the 7B, so one prompt per page
suffices — 10× faster than the per-lot crop approach.

    python l40s_batch.py --corpus corpus/surrey_plr --year 7915
    python l40s_batch.py --corpus corpus/surrey_plr  # all years
    python l40s_batch.py --corpus corpus/surrey_plr --apps 7915-0038-00
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "eval", "harness"))

import nvidia_vlm
from nvidia_vlm import vlm_chat
from eval.sheet_discipline import lot_read_pages, load_store

# NB: no literal example area values in this prompt — the model parrots
# them on pages with no readable areas (observed: 100 fabricated lots all
# with the former example area, on a landscape sheet with zero lots).
LOT_AREA_PROMPT = """This is a subdivision plan page. List every proposed LOT
you can see with its printed area. Return ONLY a JSON array; each item
{"lot":<integer>,"area_m2":<number>}. Read the lot number (large integer
printed inside each parcel) and the area (horizontal text in square metres
or hectares beneath or near the lot number). If the area is in hectares,
convert to m2 (× 10000). Omit unreadable lots. Do NOT include road widths,
dimensions, parks, adjacent-plan parcels, or lots without printed areas.
Only report numbers actually printed on this page; if no lots have printed
areas, return []. No prose, no fence."""

LOT_COUNT_PROMPT = """Look at this subdivision plan page. Count ONLY the
NUMBERED LOTS that have BOTH a lot number AND a printed area (in m2 or ha)
inside the SUBJECT subdivision boundary. Do NOT count: "FUT LOT"/"FUTURE
LOT" (no area), adjacent/reference parcels from OTHER plans, road
right-of-way, parks, remainder parcels, or any lot without a printed area.
Reply with ONLY an integer count."""


def read_page_lots(pdf_path, page_idx, dpi=200, max_side=1600,
                   max_tokens=3000):
    """Read lot+area pairs from one page. Returns (lots_list, lot_count)."""
    import fitz
    from PIL import Image
    import numpy as np

    doc = fitz.open(pdf_path)
    if page_idx >= len(doc):
        return [], 0
    page = doc[page_idx]
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    # lot+area list
    try:
        ans = vlm_chat(img, LOT_AREA_PROMPT, max_tokens=max_tokens,
                       max_side=max_side, temperature=0, timeout=180)
    except Exception as e:
        print(f"    read error: {e}")
        return [], 0
    if not ans:
        print("    read error: empty response")
        return [], 0

    lots = []
    m = re.search(r'\[.*\]', ans, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            for it in arr:
                lot = it.get("lot")
                area = it.get("area_m2")
                if lot is not None and area is not None:
                    if isinstance(lot, str):
                        lot = int(re.search(r'\d+', lot).group())
                    if isinstance(area, str):
                        area = float(re.search(r'[\d.]+', area).group())
                    if 1 <= lot <= 200 and 50 <= area <= 100000:
                        lots.append({"lot": int(lot), "area_m2": float(area)})
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass

    # lot count (for routing validation)
    lot_count = 0
    try:
        ans2 = vlm_chat(img, LOT_COUNT_PROMPT, max_tokens=100,
                        max_side=max_side, temperature=0, timeout=60)
        m2 = re.search(r'\d+', ans2)
        lot_count = int(m2.group()) if m2 else 0
    except Exception:
        pass

    # hallucination guard: a big list read on a page the count probe says
    # is empty is fabrication (observed: 100 sequential parroted lots on a
    # landscape sheet), not a probe failure — discard the list
    if len(lots) >= 10 and lot_count == 0:
        print(f"    HALLUCINATION GUARD: {len(lots)} lots read but count "
              f"probe says 0 — discarding page read")
        lots = []
    # uniform-area guard: >=10 lots all sharing one identical area with a
    # zero or wildly disagreeing count probe is the same failure
    if len(lots) >= 10:
        from collections import Counter
        top_area, top_n = Counter(l["area_m2"] for l in lots).most_common(1)[0]
        if top_n >= 0.9 * len(lots) and lot_count < len(lots) // 2:
            print(f"    HALLUCINATION GUARD: {top_n}/{len(lots)} lots share "
                  f"area {top_area}, count probe {lot_count} — discarding")
            lots = []

    return lots, lot_count


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="corpus directory")
    ap.add_argument("--year", default=None, help="limit to one 79YY year")
    ap.add_argument("--lo", type=int, default=None)
    ap.add_argument("--hi", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--out-dir", default="eval/goldens",
                    help="where to write printed-areas goldens")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip apps that already have a golden")
    ap.add_argument("--no-route", action="store_true",
                    help="read every site page, ignoring the sheet-discipline "
                         "router (eval/sheet_discipline.py)")
    ap.add_argument("--apps", default=None,
                    help="comma-separated app keys (e.g. 7915-0038-00) "
                         "to read, overriding year/lo/hi filters")
    a = ap.parse_args()
    only_apps = set(a.apps.split(",")) if a.apps else None

    manifest_path = Path(a.corpus) / "manifest.json"
    m = json.loads(manifest_path.read_text())
    disciplines = {} if a.no_route else load_store()

    # filter to fetched apps with site-plan pages
    apps = []
    for k in sorted(m):
        v = m[k]
        if v.get("status") != "fetched":
            continue
        if not v.get("site_pages"):
            continue
        match = re.fullmatch(r"(79\d{2})-(\d{4})-00", k)
        if not match:
            continue
        yr, num = match.group(1), int(match.group(2))
        if only_apps is not None and k not in only_apps:
            continue
        if a.year and yr != a.year:
            continue
        if a.lo is not None and num < a.lo:
            continue
        if a.hi is not None and num > a.hi:
            continue
        # skip page 0 (report cover), then drop the sheet classes that
        # carry no lot table — the reader invents areas on those
        site = ([p for p in v["site_pages"] if p != 0] if a.no_route
                else lot_read_pages(k, m, store=disciplines))
        if not site:
            continue
        golden_path = os.path.join(a.out_dir, f"plr_{k}.printed_areas.json")
        if a.skip_existing and os.path.exists(golden_path):
            continue
        apps.append((k, site, golden_path))

    print(f"apps to read: {len(apps)}")
    n_goldens = 0
    for i, (app, pages, golden_path) in enumerate(apps):
        pdf_path = Path(a.corpus) / f"PLR_{app}.pdf"
        if not pdf_path.exists():
            print(f"[{i+1}/{len(apps)}] {app}: PDF missing, skip")
            continue
        print(f"[{i+1}/{len(apps)}] {app}: pages {pages}")
        all_lots = []
        page_counts = {}
        page_lots_read = {}
        providers = set()
        for pg in pages:
            lots, count = read_page_lots(str(pdf_path), pg, dpi=a.dpi,
                                         max_side=a.max_side)
            if nvidia_vlm.LAST_PROVIDER:
                providers.add(nvidia_vlm.LAST_PROVIDER)
            page_counts[str(pg)] = count
            page_lots_read[str(pg)] = len(lots)
            if lots:
                print(f"  p{pg}: {len(lots)} lots, count={count}")
                all_lots.extend(lots)
            else:
                print(f"  p{pg}: 0 lots, count={count}")
            time.sleep(0.5)

        # dedupe by lot number (keep median area)
        if not all_lots:
            print(f"  {app}: no lots read, skip golden")
            continue
        from collections import defaultdict
        by_lot = defaultdict(list)
        for l in all_lots:
            by_lot[l["lot"]].append(l["area_m2"])
        golden_lots = []
        for lot in sorted(by_lot):
            areas = sorted(by_lot[lot])
            golden_lots.append({"id": f"LOT {lot}",
                                "area": areas[len(areas)//2]})
        golden = {
            "parcels": golden_lots,
            "_provenance": {
                "source": f"PLR_{app}.pdf",
                "reader": "qwen3.5-397b-a17b via "
                          + ("+".join(sorted(providers)) or "nvidia"),
                "protocol": "single list prompt per page (no grid crops)",
                "page_lot_counts": page_counts,
                "n_lots": len(golden_lots),
            },
        }
        os.makedirs(a.out_dir, exist_ok=True)
        Path(golden_path).write_text(json.dumps(golden, indent=1))
        n_goldens += 1
        print(f"  -> {golden_path} ({len(golden_lots)} lots)")

        # update manifest with lot count for routing
        v = m[app]
        val = v.get("plan_number_validation", {})
        for pg_str, count in page_counts.items():
            if pg_str not in val:
                continue
            # a zero count alongside a successful lot+area read means the
            # count probe failed (empty response), not that the sheet is
            # empty — don't poison routing with it
            if count == 0 and page_lots_read.get(pg_str, 0) > 0:
                print(f"  WARN p{pg_str}: count probe returned 0 but lots "
                      f"were read; leaving sheet_lot_count untouched")
                continue
            val[pg_str]["sheet_lot_count"] = count
            from plr_sweep import validation_route
            val[pg_str]["route"] = validation_route(val[pg_str])
        v["plan_number_validation"] = val
        manifest_path.write_text(json.dumps(m, indent=1))

    print(f"\n=== {n_goldens} goldens written to {a.out_dir} ===")


if __name__ == "__main__":
    main()
