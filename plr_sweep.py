"""Surrey PLR corpus sweep: enumerate Planning & Development Reports,
find the subdivision site-plan sheet in each, and stage them for the
drift pipeline (trace -> golden -> retrieval -> adjudication).

    python plr_sweep.py --corpus DIR probe --year 7914 --lo 100 --hi 130
    python plr_sweep.py --corpus DIR classify
    python plr_sweep.py --corpus DIR orient
    python plr_sweep.py --corpus DIR report

Reports live at
https://www.surrey.ca/sites/default/files/planning-reports/PLR_<APP>.pdf
with APP = 79YY-NNNN-00 (79YY encodes the year, NNNN a sequential file
number) — the whole archive is URL-enumerable. Downloads are throttled;
everything fetched is recorded in manifest.json with per-stage status so
the attrition (exists -> has site plan -> oriented -> traced -> adjudicated)
is reported honestly rather than papered over.
"""
import argparse
import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.surrey.ca/sites/default/files/planning-reports/PLR_{app}.pdf"
UA = {"User-Agent": "Mozilla/5.0 (plat2json research; contact papa.legba404@gmail.com)"}
VLM = "http://192.168.50.219:8080"
CLASSIFY_VERSION = 2
ORIENT_VERSION = 2
PLANNUM_VERSION = 2

CLASSIFY_Q = """Is this page a SUBDIVISION LOT LAYOUT drawing: multiple
individual NUMBERED LOTS drawn as adjacent parcels with lot numbers printed
inside them (a lotting plan / subdivision plan / proposed subdivision)?
Pages that are text, tables, location key maps on report covers, single-
building site plans, sign plans, elevation drawings, landscaping plans, or
engineering profiles do NOT count. Reply with ONLY YES or NO."""


def manifest_path(corpus):
    return Path(corpus) / "manifest.json"


def load_manifest(corpus):
    p = manifest_path(corpus)
    return json.loads(p.read_text()) if p.exists() else {}


def save_manifest(corpus, m):
    manifest_path(corpus).write_text(json.dumps(m, indent=1))


def selected(app, args):
    """Whether an application key is inside optional downstream filters."""
    match = re.fullmatch(r"(79\d{2})-(\d{4})-00", app)
    if not match:
        return False
    year, number = match.group(1), int(match.group(2))
    return ((not getattr(args, "year", None) or year == args.year) and
            (getattr(args, "lo", None) is None or number >= args.lo) and
            (getattr(args, "hi", None) is None or number <= args.hi))


def validation_route(validation):
    """Derive routing from the SHEET's lot count vs the fabric count.

    The fabric count alone is the wrong key (iter 40: a 2-lot proposal
    with a 26-parcel fabric from a later re-subdivision was misrouted
    as extraction-queue). The sheet lot count is primary; the fabric
    count corroborates or flags drift.

    Routing logic:
    - sheet_count >= 100 and fabric >= 100 -> scale-test
    - sheet_count >= 2 and fabric ~= sheet_count (within 3x) -> extraction-queue
    - sheet_count >= 2 and fabric >> sheet_count (drift: site re-subdivided) ->
      single-parcel-adjudication (the proposal lots no longer exist)
    - sheet_count <= 1 (VLM/text under-counted on a garbled scan) ->
      fall back to fabric count (give the benefit of the doubt; the
      capture/pose will fail naturally if it's drift)
    - sheet_count == 1 and fabric == 1 -> single-parcel-adjudication
    - sheet_count unknown (0) -> fabric-count fallback (pre-iter-40)
    """
    sheet_count = validation.get("sheet_lot_count", 0)
    fabric_count = validation.get("parcel_count", 0)
    if sheet_count >= 2:
        if sheet_count >= 100 and fabric_count >= 100:
            return "scale-test"
        # drift check: if the fabric has >> more parcels than the sheet
        # drew, the site was re-subdivided after this plan -> the
        # proposal lots no longer exist -> single-parcel adjudication
        if fabric_count > 0 and fabric_count > 3 * sheet_count:
            return "single-parcel-adjudication"
        return "extraction-queue"
    if sheet_count == 1 and fabric_count == 1:
        return "single-parcel-adjudication"
    # sheet_count <= 1 or 0: signal is unreliable (VLM/text under-counted
    # on a garbled raster scan). Fall back to fabric count.
    if fabric_count >= 100:
        return "scale-test"
    if fabric_count >= 2:
        return "extraction-queue"
    if fabric_count == 1:
        return "single-parcel-adjudication"
    return "fingerprint-retrieval"


def vlm_ask(png_bytes, question, timeout=600):
    b64 = base64.b64encode(png_bytes).decode()
    body = {"model": "qwen2.5-vl", "temperature": 0, "max_tokens": 10,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
    req = urllib.request.Request(
        VLM + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip().upper()


def cmd_probe(a):
    corpus = Path(a.corpus)
    corpus.mkdir(parents=True, exist_ok=True)
    m = load_manifest(a.corpus)
    consecutive_misses = 0
    for n in range(a.lo, a.hi + 1):
        app = f"{a.year}-{n:04d}-00"
        if not a.refresh and app in m and m[app].get("status") != "probe-error":
            continue
        url = BASE.format(app=app)
        dest = corpus / f"PLR_{app}.pdf"
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            dest.write_bytes(data)
            m[app] = {"status": "fetched", "url": url, "bytes": len(data)}
            consecutive_misses = 0
            print(f"{app}: fetched {len(data)//1024} KB")
        except urllib.error.HTTPError as e:
            m[app] = {"status": f"http-{e.code}", "url": url}
            if e.code in (404, 410):
                consecutive_misses += 1
            print(f"{app}: {e.code}")
        except Exception as e:
            m[app] = {"status": "probe-error", "url": url, "error": str(e)}
            print(f"{app}: ERROR {e}")
        save_manifest(a.corpus, m)
        if a.stop_after_misses and consecutive_misses >= a.stop_after_misses:
            print(f"stopping after {consecutive_misses} consecutive absent reports")
            break
        time.sleep(a.throttle)


def cmd_classify(a):
    import fitz
    m = load_manifest(a.corpus)
    for app, rec in m.items():
        if not selected(app, a):
            continue
        complete = ("site_pages" in rec and
                    rec.get("classify_version") == CLASSIFY_VERSION)
        if rec.get("status") != "fetched" or (complete and not a.refresh):
            continue
        pdf = Path(a.corpus) / f"PLR_{app}.pdf"
        try:
            doc = fitz.open(pdf)
        except Exception as e:
            rec["site_pages"] = []
            rec["classify_error"] = str(e)
            continue
        hits, errors = [], {}
        for i, page in enumerate(doc):
            # site plans are drawing sheets: mostly landscape in these
            # reports, but classify every page and let the VLM decide —
            # cheap thumbnails, one YES/NO each
            zoom = 700 / max(page.rect.width, page.rect.height)
            png = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
            try:
                ans = vlm_ask(png, CLASSIFY_Q)
            except Exception as e:
                ans = f"ERR {e}"
                errors[str(i)] = str(e)
            if ans.startswith("YES"):
                hits.append(i)
            print(f"  {app} p{i}: {ans[:20]}")
        rec["n_pages"] = len(doc)
        rec["classify_version"] = CLASSIFY_VERSION
        if errors:
            rec["classify_partial_pages"] = hits
            rec["classify_errors"] = errors
            rec.pop("site_pages", None)  # an incomplete scan must be retryable
        else:
            rec["site_pages"] = hits
            rec.pop("classify_partial_pages", None)
            rec.pop("classify_errors", None)
        save_manifest(a.corpus, m)
        state = "INCOMPLETE" if errors else "complete"
        print(f"{app}: {len(hits)} site-plan page(s) of {len(doc)}: {hits} ({state})")


def cmd_orient(a):
    import subprocess
    import sys
    m = load_manifest(a.corpus)
    for app, rec in m.items():
        if not selected(app, a):
            continue
        # Page 0 is the report cover, whose location-sketch map classifies YES
        # systematically. Derive a prior for every non-cover hit: selecting
        # only the last page hid viable rotated schedules.
        pages = [p for p in rec.get("site_pages", []) if p != 0]
        complete = (rec.get("orient_version") == ORIENT_VERSION and
                    set(rec.get("orient_pages", {})) == {str(p) for p in pages})
        if not pages or (complete and not a.refresh):
            continue
        pdf = Path(a.corpus) / f"PLR_{app}.pdf"
        priors = {} if a.refresh else dict(rec.get("orient_pages", {}))
        for page in pages:
            out = Path(a.corpus) / f"PLR_{app}.p{page}.prior.json"
            r = subprocess.run(
                [sys.executable, "orient_prior.py", str(pdf), "--page", str(page),
                 "--vlm", VLM, "-o", str(out)],
                capture_output=True, text=True, cwd=Path(__file__).parent)
            if r.returncode == 0 and out.exists():
                prior = json.loads(out.read_text())
                priors[str(page)] = {k: prior[k] for k in
                                     ("rot_prior", "rot_tol", "no_mirror", "confidence")}
                print(f"{app} p{page}: rot={prior['rot_prior']} "
                      f"conf={prior['confidence']}")
            else:
                priors[str(page)] = {"error": (r.stderr or r.stdout)[-200:]}
                print(f"{app} p{page}: orient FAILED")
        rec["orient_pages"] = priors
        rec["orient_version"] = ORIENT_VERSION
        # Retain the selected-page summary consumed by existing manifests.
        rec["orient"] = priors[str(pages[-1])]
        save_manifest(a.corpus, m)


PLANNUM_Q = """This is part of a plan drawing. If this is a REGISTERED legal
survey plan, its plan number (like EPP27233, BCP51638, NWP12345, LMP44556)
is printed near the top or in the title. Reply with ONLY the plan number,
or NONE if no such number is printed. Do not report plan numbers that
appear only in reference notes about ADJACENT plans."""

LOTCOUNT_Q = """Look at this subdivision plan page. Count ONLY the NUMBERED
LOTS that have BOTH a lot number AND a printed area (in m2 or ha) inside
the SUBJECT subdivision boundary. These are the parcels being CREATED by
this plan. Do NOT count: lots labeled "FUT LOT" or "FUTURE LOT" (no area),
adjacent/reference parcels from OTHER plans, road right-of-way, parks,
remainder parcels, or any lot without a printed area. Reply with ONLY an
integer count, or 0 if there are no such lots."""


def _sheet_lot_count(page, vlm_url):
    """Estimate how many subject lots the sheet draws, for routing.

    The fabric parcel count is the wrong routing key (iter 40: a 2-lot
    proposal with a 26-parcel fabric from a later re-subdivision was
    misrouted as extraction-queue). The sheet's own lot count is the
    right key: it says whether this is a real subdivision (>=2 lots to
    extract) or a single-parcel adjudication.

    Two signals, combined:
    1. Text-layer: count distinct "LOT N" tokens (cheap, positional,
       reliable on vector pages with a text layer).
    2. VLM: ask the model to count lots with printed areas (works on
       scans with no text layer, but the 7B over-counts context lots).

    Take the MINIMUM of the two (both over-count; the text layer counts
    context lots too, the VLM counts FUT LOTs). A true 2-lot sheet gives
    min(text_lots, vlm_count) <= ~5, which flags drift vs a 26-parcel
    fabric. A 42-lot sheet gives min >= ~40, which is extraction.
    """
    import fitz  # imported in cmd_plannum; safe to re-import here
    # 1. text-layer lot count
    text_lots = 0
    try:
        words = page.get_text("words")
        lot_labels = set()
        for w in words:
            word = w[4].upper().strip()
            if word == "LOT":
                # check if next word is a number
                pass  # simplified; just count "LOT" tokens
            if word.startswith("LOT") and len(word) > 3:
                lot_labels.add(word)
        # count "LOT" followed by a number in the text
        txt = page.get_text()
        import re as _re
        for m in _re.finditer(r"\bLOT\s*(\d{1,3})\b", txt, _re.IGNORECASE):
            lot_labels.add(int(m.group(1)))
        text_lots = len(lot_labels)
    except Exception:
        pass
    # 2. VLM count
    vlm_count = 0
    try:
        pix = page.get_pixmap(dpi=250, colorspace=fitz.csRGB)
        png = pix.tobytes("png")
        ans = vlm_ask(png, LOTCOUNT_Q, timeout=120)
        m = re.search(r"\d+", ans)
        vlm_count = int(m.group()) if m else 0
    except Exception:
        pass
    # take the maximum (both can under-count on garbled scans; the max
    # is the better lower bound on the true lot count). A true 2-lot
    # sheet gives max ~5-8 (text counts context lots), which still flags
    # drift vs a 26-parcel fabric. A 42-lot sheet gives max >= ~30.
    count = max(text_lots, vlm_count) if text_lots or vlm_count else 0
    return count


def cmd_plannum(a):
    """Registered-plan detection: a Schedule-A page that prints its own plan
    number is a REGISTERED plan (free extraction-regime document, and the
    number is the fabric retrieval key). Proposals print no plan number."""
    import fitz
    import re as _re
    from fabric_providers import fetch_parcelmap_bc
    m = load_manifest(a.corpus)
    for app, rec in m.items():
        if not selected(app, a):
            continue
        pages = [p for p in rec.get("site_pages", []) if p != 0]
        complete = ("plan_numbers" in rec and
                    rec.get("plannum_version") == PLANNUM_VERSION)
        if not pages or (complete and not a.refresh):
            continue
        pdf = Path(a.corpus) / f"PLR_{app}.pdf"
        doc = fitz.open(pdf)
        nums, errors = {}, {}
        for pg in pages:
            page = doc[pg]
            # plan numbers print top-right; read the top strip at 2x
            W, H = page.rect.width, page.rect.height
            clip = fitz.Rect(0, 0, W, 0.25 * H)
            zoom = 1400 / max(clip.width, clip.height)
            png = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom),
                                  clip=clip).tobytes("png")
            try:
                ans = vlm_ask(png, PLANNUM_Q)
            except Exception as e:
                ans = f"ERR {e}"
                errors[str(pg)] = str(e)
            mt = _re.search(r"\b(EPP|EPS|BCP|BCS|NWP|LMP|LMS|VIP|KAP)\s?"
                            r"(\d{3,6})\b", ans.upper())
            if mt:
                nums[str(pg)] = mt.group(1) + mt.group(2)
            print(f"  {app} p{pg}: {ans[:30]!r}"
                  + (f" -> {nums.get(str(pg))}" if str(pg) in nums else ""))
        # Read the sheet's subject-lot count for routing (iter 40 fix:
        # fabric count alone misroutes drift-regime proposals). One VLM
        # call per page that printed a plan number.
        sheet_counts = {}
        for pg in nums:
            sheet_counts[pg] = _sheet_lot_count(doc[int(pg)], VLM)
            if sheet_counts[pg]:
                print(f"  {app} p{pg}: ~{sheet_counts[pg]} subject lots on sheet")
        rec["plannum_version"] = PLANNUM_VERSION
        if errors:
            rec["plan_numbers_partial"] = nums
            rec["plannum_errors"] = errors
            rec.pop("plan_numbers", None)
            save_manifest(a.corpus, m)
            continue

        validations = {}
        for pg, plan in nums.items():
            try:
                snap = fetch_parcelmap_bc(plan)
                count = len(snap["parcels"])
                snapshot = Path(a.corpus) / f"PLR_{app}.p{pg}.fabric.{plan}.json"
                if count:
                    snapshot.write_text(json.dumps(snap, indent=1))
                validations[pg] = {
                    "plan": plan,
                    "status": "matched" if count else "zero-hit",
                    "parcel_count": count,
                    "sheet_lot_count": sheet_counts.get(pg, 0),
                    "interest_count": len(snap.get("interests", [])),
                    "route": validation_route({
                        "parcel_count": count,
                        "sheet_lot_count": sheet_counts.get(pg, 0),
                    }),
                    "snapshot": snapshot.name if count else None,
                }
            except Exception as e:
                validations[pg] = {"plan": plan, "status": "error", "error": str(e)}
        rec["plan_numbers"] = nums
        rec["plan_number_validation"] = validations
        rec.pop("plan_numbers_partial", None)
        rec.pop("plannum_errors", None)
        save_manifest(a.corpus, m)


def cmd_report(a):
    m = load_manifest(a.corpus)
    total = len(m)
    fetched = [k for k, r in m.items() if r.get("status") == "fetched"]
    with_plan = [k for k in fetched if m[k].get("site_pages")]
    oriented = [k for k in with_plan
                if any(p.get("rot_prior") is not None
                       for p in m[k].get("orient_pages", {}).values()) or
                m[k].get("orient", {}).get("rot_prior") is not None]
    registered = [(k, pg, v) for k in fetched
                  for pg, v in m[k].get("plan_number_validation", {}).items()
                  if validation_route(v) in ("extraction-queue", "scale-test")]
    adjudicate = [(k, pg, v) for k in fetched
                  for pg, v in m[k].get("plan_number_validation", {}).items()
                  if validation_route(v) == "single-parcel-adjudication"]
    fingerprint = [(k, pg, v) for k in fetched
                   for pg, v in m[k].get("plan_number_validation", {}).items()
                   if v.get("status") == "zero-hit"]
    print(f"probed:   {total}")
    print(f"fetched:  {len(fetched)}  "
          f"({total - len(fetched)} absent/error)")
    print(f"site plan found: {len(with_plan)}")
    print(f"oriented (prior derived): {len(oriented)}")
    print(f"fabric-validated registered plans: {len(registered)}")
    print(f"single-parcel reads -> adjudication: {len(adjudicate)}")
    print(f"zero-hit reads -> fingerprint retrieval: {len(fingerprint)}")
    for k, pg, v in registered:
        scale = " SCALE-TEST" if v.get("parcel_count", 0) >= 100 else ""
        sheet = v.get("sheet_lot_count", "?")
        print(f"  extraction: {k} p{pg} {v['plan']} "
              f"(fabric {v['parcel_count']}, sheet ~{sheet} lots){scale}")
    for k in fetched:
        r = m[k]
        o = r.get("orient", {})
        print(f"  {k}: pages={r.get('n_pages', '?')} "
              f"site={r.get('site_pages', '?')} "
              f"rot={o.get('rot_prior', '-')} conf={o.get('confidence', '-')}")


def main():
    def add_range_filters(parser):
        parser.add_argument("--year", help="limit to one 79YY application year")
        parser.add_argument("--lo", type=int, default=None, help="minimum sequence number")
        parser.add_argument("--hi", type=int, default=None, help="maximum sequence number")

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="corpus directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="enumerate + download PLR PDFs")
    p.add_argument("--year", required=True, help="79YY, e.g. 7914")
    p.add_argument("--lo", type=int, default=1)
    p.add_argument("--hi", type=int, default=50)
    p.add_argument("--throttle", type=float, default=1.0)
    p.add_argument("--stop-after-misses", type=int, default=0, metavar="N",
                   help="stop after N consecutive HTTP 404/410 responses (0 = disabled)")
    p.add_argument("--refresh", action="store_true", help="re-probe existing records")
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("classify", help="find site-plan pages (VLM)")
    p.add_argument("--refresh", action="store_true", help="rerun even completed current-version records")
    add_range_filters(p)
    p.set_defaults(fn=cmd_classify)
    p = sub.add_parser("orient", help="derive pose priors (orient_prior.py)")
    p.add_argument("--refresh", action="store_true", help="rerun all candidate pages")
    add_range_filters(p)
    p.set_defaults(fn=cmd_orient)
    p = sub.add_parser("plannum", help="detect registered-plan pages + plan numbers")
    p.add_argument("--refresh", action="store_true", help="rerun reads and fabric validation")
    add_range_filters(p)
    p.set_defaults(fn=cmd_plannum)
    p = sub.add_parser("report", help="attrition summary")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
