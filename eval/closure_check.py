#!/usr/bin/env python3
"""closure_check.py — closure-verify printed-areas goldens via course reads.

For each golden app, ask the VLM to transcribe every lot's boundary course
list (bearings + distances, curve rows where printed) from the site pages,
then close each ring with close_arc_traverse, brute-forcing unknown course
directions and curve turns. A lot is CLOSURE-VERIFIED when its ring closes
at survey precision AND the computed area matches the golden's printed
area — the only check that needs nothing but the sheet itself.

Expect low recall on dense sheets (small text beats the resolution); this
is a promotion tier, not a filter. Results -> eval/goldens/_closure_check.json
(read by the labeller).

    python eval/closure_check.py --max-lots 8            # default subset
    python eval/closure_check.py --apps 7914-0166-00
"""
import argparse
import glob
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "corpus" / "surrey_plr"
GOLDENS = ROOT / "eval" / "goldens"
OUT = GOLDENS / "_closure_check.json"

from close_arc_traverse import close_traverse  # noqa: E402
from nvidia_vlm import vlm_chat  # noqa: E402

LOCATE_PROMPT = """This is a subdivision plan page. The SUBJECT subdivision
(bold boundary) contains exactly these lots: {lot_hint}. Locate EACH of
them — the parcel whose printed area matches — and give its approximate
bounding box as fractions of the page (x0,y0 top-left to x1,y1
bottom-right, 0.0-1.0). Ignore same-numbered lots of adjacent plans.
Return ONLY JSON: [{{"lot":<int>,"bbox":[x0,y0,x1,y1]}}, ...].
No prose, no fence."""

COURSE_PROMPT = """This crop of a subdivision plan is centred on LOT {lot}.
Transcribe LOT {lot}'s boundary course list: go clockwise around the lot
boundary and record each printed bearing (degrees minutes seconds, as
printed, no N/S/E/W letters) and distance in metres. Include a course even
if only its distance is printed (bearing null). For a curved boundary
transcribe its curve row: radius and central angle delta. If a corner
shows a small witness offset (a distance like 0.300 marked WT), ADD it to
the adjacent course's distance. The printed area inside the lot is NOT a
course. Return ONLY JSON:
[{{"bearing":"89 55 40","distance_m":20.266}} or
{{"curve":{{"radius_m":370.0,"delta":"6 10 04"}}}} ...]
Use ONLY values printed on the sheet. No prose, no fence."""


def dms(s):
    p = [float(x) for x in re.findall(r"[\d.]+", str(s))]
    while len(p) < 3:
        p.append(0.0)
    return p[0] + p[1] / 60 + p[2] / 3600


def extract_json(text):
    """First JSON array in text, tolerant of trailing prose."""
    i = text.find("[")
    if i < 0:
        raise ValueError("no JSON array")
    return json.JSONDecoder().raw_decode(text[i:])[0]


def close_missing_bearing(courses, printed_area):
    """Exactly one line course lacks a bearing: solve its direction from
    the closing vector; misclosure = |solved length - printed length|."""
    import math
    known = [c for c in courses
             if "curve" not in c and c.get("bearing") is not None]
    missing = [c for c in courses
               if "curve" not in c and c.get("bearing") is None]
    if len(missing) != 1 or any("curve" in c for c in courses):
        return None
    if any(not k.get("distance_m") for k in known):
        return None
    dist_u = float(missing[0].get("distance_m") or 0)
    if not dist_u or len(known) < 2:
        return None
    best = None
    for flips in itertools.product((0, 180), repeat=len(known)):
        sx = sy = per = 0.0
        for (c, f) in zip(known, flips):
            az = (dms(c["bearing"]) + f) % 360
            d = float(c["distance_m"])
            sx += d * math.sin(math.radians(az))
            sy += d * math.cos(math.radians(az))
            per += d
        need = math.hypot(sx, sy)
        mis = abs(need - dist_u)
        if best and mis >= best["misclosure"]:
            continue
        # rebuild ring in course order with the solved azimuth for area
        az_u = math.degrees(math.atan2(-sx, -sy)) % 360
        cs, ki = [], 0
        for c in courses:
            if c.get("bearing") is None:
                cs.append({"line_az": (az_u, dist_u)})
            else:
                cs.append({"line_az": ((dms(c["bearing"]) + flips[ki]) % 360,
                                       float(c["distance_m"]))})
                ki += 1
        r = close_traverse(cs)
        r["misclosure"] = mis  # length residual is the honest statistic
        per_all = per + dist_u
        r["precision"] = (f"1:{int(per_all / mis)}" if mis > 1e-9 else "exact")
        best = r
    return best


def close_ring(courses, printed_area):
    """Brute-force directions/turns; return best closure result or None."""
    lines, curves = [], []
    for c in courses:
        if "curve" in c:
            cv = c["curve"]
            if not cv.get("radius_m") or not cv.get("delta"):
                return None
            curves.append((float(cv["radius_m"]), dms(cv["delta"])))
        else:
            if not c.get("distance_m"):
                return None
            if c.get("bearing") is None:
                return close_missing_bearing(courses, printed_area)
            lines.append((dms(c["bearing"]), float(c["distance_m"])))
    n = len(lines) + len(curves)
    if n < 3 or 2 ** len(lines) * 2 ** len(curves) > 4096:
        return None
    best = None
    for flips in itertools.product((0, 180), repeat=len(lines)):
        for turns in itertools.product((1, -1), repeat=len(curves)):
            cs, li, ci = [], 0, 0
            ok = True
            for c in courses:
                if "curve" in c:
                    R, delta = curves[ci]
                    d, m = divmod(delta * 3600, 3600)
                    mm, ss = divmod(m, 60)
                    if not cs:
                        ok = False
                        break  # curve can't lead (needs tangent-in)
                    cs.append({"curve": (R, (d, mm, ss), turns[ci])})
                    ci += 1
                else:
                    az, dist = lines[li]
                    cs.append({"line_az": ((az + flips[li]) % 360, dist)})
                    li += 1
            if not ok:
                continue
            try:
                r = close_traverse(cs)
            except (ValueError, ZeroDivisionError):
                continue
            if best is None or r["misclosure"] < best["misclosure"]:
                best = r
    return best


def verdict(res, printed):
    if res is None:
        return "unreadable"
    per = res["perimeter"] or 1
    ratio = per / res["misclosure"] if res["misclosure"] > 1e-9 else 1e9
    area_ok = printed and abs(res["area_sqft"] - printed) / printed <= 0.01
    if ratio >= 5000 and area_ok:
        return "closure-verified"
    if ratio >= 2000:
        return "closes-area-mismatch" if not area_ok else "closes-loose"
    return "no-close"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", default=None)
    ap.add_argument("--max-lots", type=int, default=8)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--max-side", type=int, default=2400)
    a = ap.parse_args()

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = []
    for gp in sorted(glob.glob(str(GOLDENS / "plr_79*.printed_areas.json"))):
        app = re.search(r"plr_(.+)\.printed_areas", gp).group(1)
        g = json.loads(Path(gp).read_text())
        if a.apps and app not in a.apps.split(","):
            continue
        if not a.apps and app in results:
            continue  # resume: already checked
        if not a.apps and len(g["parcels"]) > a.max_lots:
            continue
        todo.append((app, g))
    print(f"apps to closure-check: {len(todo)}")

    import fitz
    from PIL import Image
    for i, (app, g) in enumerate(todo):
        printed = {int(p["id"].split()[1]): p["area"] for p in g["parcels"]}
        pages = [int(k) for k in g["_provenance"].get("page_lot_counts", {})]
        pdf = CORPUS / f"PLR_{app}.pdf"
        if not pdf.exists() or not pages:
            continue
        print(f"[{i+1}/{len(todo)}] {app}: {len(printed)} lots, pages {pages}")
        doc = fitz.open(str(pdf))
        lots_out = {}
        for pg in pages:
            if pg >= len(doc):
                continue
            page = doc[pg]
            # pass 1: locate lots (cheap, low-res)
            pix = page.get_pixmap(dpi=150, colorspace=fitz.csRGB)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            try:
                hint = ", ".join(f"LOT {k} ({v} m2)"
                                 for k, v in sorted(printed.items()))
                ans = vlm_chat(img, LOCATE_PROMPT.format(lot_hint=hint),
                               max_tokens=2000,
                               max_side=1024, temperature=0, timeout=180)
                boxes = {}
                for e in extract_json(ans):
                    lot, bbox = e.get("lot"), e.get("bbox") or []
                    if lot in printed and len(bbox) == 4 and lot not in boxes:
                        boxes[lot] = bbox
                print(f"  p{pg}: located {sorted(boxes)}")
            except Exception as e:
                print(f"  p{pg}: locate failed: {e}")
                continue
            # pass 2: one high-res crop + course read per lot
            r = page.rect
            RANK = {"closure-verified": 0, "closes-loose": 1,
                    "closes-area-mismatch": 2, "no-close": 3,
                    "unreadable": 4}
            for lot, (x0, y0, x1, y1) in sorted(boxes.items()):
                if lot in lots_out:
                    continue
                res, v, courses = None, "unreadable", []
                for attempt, margin in enumerate((0.6, 0.8, 1.0)):
                    mx = (x1 - x0) * margin + 0.03
                    my = (y1 - y0) * margin + 0.03
                    clip = fitz.Rect(max(0, (x0 - mx)) * r.width,
                                     max(0, (y0 - my)) * r.height,
                                     min(1, (x1 + mx)) * r.width,
                                     min(1, (y1 + my)) * r.height)
                    if clip.is_empty or clip.width < 5 or clip.height < 5:
                        continue
                    pix = page.get_pixmap(dpi=a.dpi, clip=clip,
                                          colorspace=fitz.csRGB)
                    import io
                    crop = Image.open(io.BytesIO(pix.tobytes("png")))
                    try:
                        ans = vlm_chat(crop, COURSE_PROMPT.format(lot=lot),
                                       max_tokens=3000, max_side=a.max_side,
                                       temperature=0, timeout=240)
                        cs = extract_json(ans)
                    except Exception as e:
                        print(f"  LOT {lot} try{attempt+1}: read failed: "
                              f"{str(e)[:80]}")
                        continue
                    r2 = close_ring(cs, printed[lot])
                    v2 = verdict(r2, printed[lot])
                    better = (RANK[v2], r2["misclosure"] if r2 else 9e9) < \
                             (RANK[v], res["misclosure"] if res else 9e9)
                    if better:
                        res, v, courses = r2, v2, cs
                    if v == "closure-verified":
                        break
                lots_out[lot] = {
                    "verdict": v,
                    "n_courses": len(courses),
                    "misclosure_m": round(res["misclosure"], 4) if res else None,
                    "precision": res["precision"] if res else None,
                    "computed_area": round(res["area_sqft"], 2) if res else None,
                    "printed_area": printed[lot],
                }
                print(f"  LOT {lot}: {v}"
                      + (f" ({res['precision']}, {res['area_sqft']:.1f} vs "
                         f"{printed[lot]})" if res else ""))
        n_ver = sum(1 for v in lots_out.values()
                    if v["verdict"] == "closure-verified")
        results[app] = {"lots": {str(k): v for k, v in sorted(lots_out.items())},
                        "n_lots": len(printed), "n_read": len(lots_out),
                        "n_verified": n_ver}
        OUT.write_text(json.dumps(results, indent=1, sort_keys=True))
        print(f"  => {n_ver}/{len(printed)} closure-verified")

    print(f"\nresults -> {OUT}")


if __name__ == "__main__":
    main()
