#!/usr/bin/env python3
"""sheet_discipline.py — per-sheet title-block read: which drawing
discipline produced this sheet, who prepared it, and for whom.

Attribution alone (eval/titleblock_attrib.py) reads one sheet per app and
asks only "which firm". Two failure modes came out of that:

  * lot reads ran on landscape and architectural sheets, where the reader
    invented lot areas because the sheet has no lot table to read;
  * client "PREPARED FOR" blocks were harvested as if they named the
    preparing firm, so developers got filed as engineering companies.

Both are the same missing fact — what kind of sheet this is, and which
side of the title block a name sits on. This sweeps every site page and
records it, so the batch readers can route: lots are read off surveying
and engineering sheets only.

    python eval/sheet_discipline.py [--limit N] [--apps a,b]

Writes corpus/surrey_plr/sheet_disciplines.json, keyed "<app>#<page>".
Import `lot_read_pages(app, manifest)` to get the routed page list.
"""
import argparse
import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "corpus" / "surrey_plr"
STORE = CORPUS / "sheet_disciplines.json"

import fitz  # noqa: E402
from PIL import Image  # noqa: E402
from nvidia_vlm import vlm_chat_many  # noqa: E402

# The router fails open: it drops only the disciplines there is positive
# evidence against, because an illegible title block on a real survey
# sheet must not cost us the lot read. Landscape and architectural sheets
# carry no lot table and are where the reader invented areas; city GIS
# context maps (COSMOS) are worse than empty, because their parcels are
# labelled with street addresses that read as plausible lot numbers.
SKIP_DISCIPLINES = {"landscape", "architecture", "city-map", "report-text"}

# Staff-report prose pages sit in site_pages alongside the drawings, and
# they carry zoning-requirement tables whose numbers read as lot areas
# (observed: 7914-0155-00 p4, an RF-10 minimum-lot-area table banked as
# six lots). English function words are the giveaway: reports are written
# in sentences, drawings are labels and abbreviations.
#
# Density, not raw count. A first cut counted lowercase word triples and
# flagged 7914-0248-00 p7 — a real "BC LAND SURVEYORS PROPOSED
# SUBDIVISION" plan whose scan OCR'd into enough lowercase noise to pass.
# Measured stopwords per 1k chars: staff reports 37-51, OCR-noisy survey
# scans 15, clean drawings under 4. The gap between 15 and 37 is the
# margin this threshold sits in.
STOPWORDS = re.compile(
    r"\b(the|of|and|is|are|to|for|that|with|shall|been|has|have|will|be|in"
    r"|on|as|by)\b")
PROSE_PER_1K = 25
PROSE_MIN_ABS = 25


def prose_score(page):
    """Stopwords per 1000 chars of text layer, and the raw count."""
    t = page.get_text().lower()
    n = len(STOPWORDS.findall(t))
    return (1000.0 * n / len(t)) if t else 0.0, n


def is_report_text(page):
    per1k, n = prose_score(page)
    return per1k >= PROSE_PER_1K and n >= PROSE_MIN_ABS, per1k, n

# The approving authority is never the preparing firm, whatever the
# title block says. Its name appears on city-produced maps and on the
# approval stamp of drawings prepared by someone else.
AUTHORITY = re.compile(r"city of surrey|cosmos|land title office", re.I)

PROMPT = """These are three edge crops (bottom strip, right edge, left
edge) of one sheet from a land-development drawing set. They overlap and
show the same sheet. Read the TITLE BLOCK, wherever it appears.

Report, as JSON only, with no prose:

{"discipline": "<one of: surveying, engineering, landscape,
architecture, city-map, planning, other, unknown>",
 "sheet_title": "<the sheet's own title, or null>",
 "prepared_by": {"firm": "<company that drew the sheet, or null>",
                 "phone": "<digits, or null>", "email": "<or null>"},
 "prepared_for": "<the client/owner the sheet names, or null>"}

Rules:
- "discipline" is what this sheet is, judged from its title and the
  preparing firm's own description of itself. A subdivision or reference
  plan prepared by a land surveyor is "surveying". Grading, servicing,
  drainage, road and utility sheets are "engineering". Planting, tree
  retention, streetscape and open-space sheets are "landscape". Building
  plans, elevations and unit layouts are "architecture". A municipal GIS
  or online-mapping printout — a screenshot-style context map of existing
  parcels, whose parcels are labelled with street addresses rather than
  lot numbers and areas — is "city-map", even though it shows property
  lines and was produced by a public authority rather than a firm.
- "prepared_by" is the firm that produced the drawing. "prepared_for" is
  whoever it was produced for — an owner, developer or applicant. Never
  put a client in prepared_by. If the block is only a client block, leave
  prepared_by null.
- The City of Surrey is the approving authority, not the preparing firm.
- Report only what is printed. Use null for anything not legible."""

VALID = {"surveying", "engineering", "landscape", "architecture",
         "city-map", "planning", "other", "unknown"}


def norm_name(n):
    n = re.sub(r"\s+", " ", n or "").strip().rstrip(".")
    n = re.sub(r"\s+(Inc|Ltd|Co|Corp)\.?$", "", n, flags=re.I)
    return n or None


def firm_name(n):
    """A preparing-firm name, or None if it is really the authority."""
    n = norm_name(n)
    return None if n and AUTHORITY.search(n) else n


def load_store():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


def lot_read_pages(app, manifest, store=None):
    """Site pages for `app` that are worth running a lot read on.

    Sheets classified into SKIP_DISCIPLINES are dropped. Sheets not yet
    swept, or swept but unreadable, are kept — the router narrows the
    read, it never silently reads nothing on missing evidence.
    """
    store = load_store() if store is None else store
    pages = [p for p in (manifest.get(app, {}).get("site_pages") or []) if p != 0]
    return [p for p in pages
            if (store.get(f"{app}#{p}") or {}).get("discipline")
            not in SKIP_DISCIPLINES]


def read_sheet(page, dpi):
    """Render the two title-block crops and ask the VLM about the sheet."""
    # bottom strip and right edge are the conventional title-block homes on
    # engineering sets; surveyors' sketch plans often letter the firm down
    # the left edge instead, so all three go in one call.
    r = page.rect
    crops = []
    for clip in (fitz.Rect(0, r.height * 0.78, r.width, r.height),
                 fitz.Rect(r.width * 0.72, 0, r.width, r.height),
                 fitz.Rect(0, 0, r.width * 0.28, r.height)):
        pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=fitz.csRGB)
        crops.append(Image.open(io.BytesIO(pix.tobytes("png"))))
    ans = vlm_chat_many(crops, PROMPT, max_tokens=400, max_side=2000,
                        temperature=0, timeout=180)
    m = re.search(r"\{.*\}", ans or "", re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in reply: {(ans or '')[:120]!r}")
    return json.loads(m.group(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after N sheets (pilot runs)")
    ap.add_argument("--apps", default=None, help="comma-separated app keys")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--redo", action="store_true",
                    help="re-read sheets already in the store")
    ap.add_argument("--text-pass", action="store_true",
                    help="free pass: mark prose pages report-text from the "
                         "PDF text layer, no API calls, then exit")
    a = ap.parse_args()
    only = set(a.apps.split(",")) if a.apps else None

    manifest = json.loads((CORPUS / "manifest.json").read_text())
    store = load_store()

    todo = []
    for app, v in sorted(manifest.items()):
        if not isinstance(v, dict) or v.get("status") != "fetched":
            continue
        if not re.fullmatch(r"79\d{2}-\d{4}-00", app):
            continue
        if only is not None and app not in only:
            continue
        pdf = CORPUS / f"PLR_{app}.pdf"
        if not pdf.exists():
            continue
        for pg in [p for p in (v.get("site_pages") or []) if p != 0]:
            if not a.redo and not a.text_pass and f"{app}#{pg}" in store:
                continue
            todo.append((app, pg, pdf))

    if a.text_pass:
        n = restored = 0
        for app, pg, pdf in todo:
            doc = fitz.open(pdf)
            report, per1k, cnt = is_report_text(doc[pg])
            doc.close()
            key = f"{app}#{pg}"
            rec = store.get(key, {"app": app, "page": pg})
            # a sheet the VLM sweep never reached (or errored on) still
            # gets a record here; unknown keeps the router failing open
            rec.setdefault("discipline", "unknown")
            rec["prose_per_1k"] = round(per1k, 1)
            if report and rec.get("discipline") != "report-text":
                rec["reclassified_from"] = rec.get("discipline")
                rec["discipline"] = "report-text"
                n += 1
                print(f"  {key}: {rec['reclassified_from']} -> report-text "
                      f"({per1k:.0f}/1k)")
            elif not report and rec.get("discipline") == "report-text":
                # an earlier, looser pass marked this; give it back
                rec["discipline"] = rec.pop("reclassified_from", None) or "unknown"
                restored += 1
                print(f"  {key}: report-text -> {rec['discipline']} "
                      f"(restored, only {per1k:.0f}/1k)")
            store[key] = rec
        STORE.write_text(json.dumps(store, indent=1, sort_keys=True))
        print(f"\n{n} marked report-text, {restored} restored, "
              f"over {len(todo)} scanned")
        return
    if a.limit:
        todo = todo[:a.limit]
    print(f"sheets to classify: {len(todo)}")

    n_ok = 0
    for i, (app, pg, pdf) in enumerate(todo):
        try:
            doc = fitz.open(pdf)
            d = read_sheet(doc[pg], a.dpi)
            doc.close()
        except Exception as e:
            print(f"[{i+1}/{len(todo)}] {app} p{pg}: error {str(e)[:80]}")
            continue
        disc = str(d.get("discipline") or "unknown").strip().lower()
        # the model occasionally answers "landscape architecture"; the
        # first matching word decides, and anything off-menu is unknown.
        if disc not in VALID:
            disc = next((w for w in VALID if w in disc), "unknown")
        by = d.get("prepared_by") or {}
        if not isinstance(by, dict):
            by = {"firm": by}
        phone = re.sub(r"\D", "", str(by.get("phone") or ""))[-10:] or None
        store[f"{app}#{pg}"] = {
            "app": app, "page": pg, "discipline": disc,
            "sheet_title": d.get("sheet_title"),
            "firm": firm_name(by.get("firm")), "phone": phone,
            "email": (by.get("email") or "").lower() or None,
            "prepared_for": norm_name(d.get("prepared_for")),
        }
        n_ok += 1
        print(f"[{i+1}/{len(todo)}] {app} p{pg}: {disc:12} "
              f"{firm_name(by.get('firm'))!r} for {norm_name(d.get('prepared_for'))!r}")
        if (i + 1) % 10 == 0:
            STORE.write_text(json.dumps(store, indent=1, sort_keys=True))
        time.sleep(0.3)

    STORE.write_text(json.dumps(store, indent=1, sort_keys=True))
    print(f"\n{n_ok}/{len(todo)} classified")
    c = Counter(v["discipline"] for v in store.values())
    for k, n in c.most_common():
        flag = "  (skipped by router)" if k in SKIP_DISCIPLINES else "  (lot reads)"
        print(f"  {n:4}  {k:12}{flag}")


if __name__ == "__main__":
    main()
