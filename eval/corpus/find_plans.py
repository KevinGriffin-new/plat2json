#!/usr/bin/env python3
"""find_plans.py - optional corpus finder for plat2json eval candidates.

Discovers PUBLIC survey-plan / subdivision-plan PDFs (for example municipal
council-agenda attachments) and records their provenance, so a person can
later key them into eval sets. It finds candidates only: nothing it writes is
a golden, and every candidate stays UNLABELED until someone keys it.

Two modes:
  * Exa search (optional): used only when the EXA_API_KEY environment variable
    is set and --offline is not given. Queries come from a text file
    (eval/corpus/queries_bc.txt). Requests are capped by --max-queries and
    --max-results because Exa credits are limited.
  * Offline (default without a key): reads a hand-supplied URL list
    (--urls, .txt or .csv) and/or re-verifies an existing candidates file
    (--candidates). Never fails because Exa is missing.

    python eval/corpus/find_plans.py --urls my_urls.txt --out candidates.json
    EXA_API_KEY=... python eval/corpus/find_plans.py --max-queries 3 \
        --max-results 10 --out /some/cache/candidates_bc.json \
        --download /some/cache/pdfs

Output: a candidates JSON, one record per PDF (see RECORD_FIELDS). PDFs are
never committed: municipal agenda PDFs carry no stated license, so records
keep the URL plus sha256 only (license "unknown", redistribute false), the
same URL-only pattern as eval/manifest.json entries with redistribute false.
Downloads go to a cache directory outside git.

Split: each record gets "split" = dev or heldout from a sha256 hash (content
sha256 once downloaded, else the URL). Held-out candidates are never used for
prompts, few-shot examples or tuning, matching the repo's frozen-set rules.

Stdlib only. Triage uses PyMuPDF and vector_plan.looks_scanned when they are
importable, and falls back to poppler (pdfinfo / pdftotext) otherwise.
"""
import argparse
import csv
import datetime as _dt
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_QUERIES = os.path.join(HERE, "queries_bc.txt")

EXA_SEARCH_URL = "https://api.exa.ai/search"
USER_AGENT = "plat2json-corpus-finder (eval candidate discovery)"
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_PAGE_BYTES = 10 * 1024 * 1024

SCHEMA_VERSION = 1
RECORD_FIELDS = [
    "url", "source_page", "title", "municipality", "host", "doc_date",
    "plan_number", "exa_query", "discovered_by", "retrieved_at", "sha256",
    "bytes", "license", "redistribute", "label_status", "split",
    "split_basis", "kind_guess", "triage", "download_error", "aliases",
]

# Host fragments -> municipality label. Generic place names, not sheets.
HOST_MUNICIPALITIES = [
    ("mapleridge", "Maple Ridge"), ("maple-ridge", "Maple Ridge"),
    ("vernon", "Vernon"), ("coquitlam", "Coquitlam"),
    ("langleycity", "Langley City"), ("tol", "Township of Langley"),
    ("langleytownship", "Township of Langley"), ("surrey", "Surrey"),
    ("abbotsford", "Abbotsford"), ("chilliwack", "Chilliwack"),
    ("mission", "Mission"), ("pittmeadows", "Pitt Meadows"),
    ("burnaby", "Burnaby"), ("richmond", "Richmond"),
    ("vancouver", "Vancouver"), ("northvancouver", "North Vancouver"),
    ("westvancouver", "West Vancouver"), ("delta", "Delta"),
    ("kamloops", "Kamloops"), ("kelowna", "Kelowna"), ("nanaimo", "Nanaimo"),
    ("victoria", "Victoria"), ("saanich", "Saanich"), ("squamish", "Squamish"),
    ("penticton", "Penticton"), ("princegeorge", "Prince George"),
    ("courtenay", "Courtenay"), ("campbellriver", "Campbell River"),
    ("whistler", "Whistler"), ("rmow", "Whistler"),
    ("rdco", "Regional District of Central Okanagan"),
    ("sooke", "Sooke"), ("lakecountry", "Lake Country"), ("portmoody", "Port Moody"),
    ("newwestcity", "New Westminster"), ("newwestminster", "New Westminster"),
    ("white-rock", "White Rock"), ("whiterock", "White Rock"),
]
TEXT_MUNICIPALITIES = sorted(
    {m for _, m in HOST_MUNICIPALITIES} | {"Langley", "Port Coquitlam"},
    key=len, reverse=True)

PLAN_NO_RE = re.compile(
    r"\b(?:(?:subdivision|reference|explanatory|strata)?\s*plan\s*"
    r"(?:no\.?|number|#)?\s*[:\-]?\s*)?"
    r"\b((?:EPP|EPS|EPP|NEP|NWP|LMP|LMS|KAP|KAS|VIP|VIS|BCP|VAS|VAP|PGP|PGS)"
    r"\s?\d{3,6})\b", re.I)
PLAN_NO_GENERIC_RE = re.compile(
    r"\bplan\s+(?:no\.?|number|#)\s*[:\-]?\s*([A-Z]{0,4}\s?\d{2,7}[A-Z]?)\b", re.I)

MONTHS = ("january|february|march|april|may|june|july|august|september|"
          "october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|"
          "oct|nov|dec")
DATE_PATTERNS = [
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(" + MONTHS + r")\.?\s+(\d{1,2}),?\s+(\d{4})\b", re.I),
    re.compile(r"\b(\d{1,2})\s+(" + MONTHS + r")\.?,?\s+(\d{4})\b", re.I),
]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def now_iso():
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_url(url):
    """Canonical form for dedupe: lowercase scheme/host, no fragment."""
    url = (url or "").strip()
    p = urllib.parse.urlsplit(url)
    scheme = (p.scheme or "https").lower()
    host = p.netloc.lower()
    path = p.path or "/"
    query = p.query
    # eScribe attachment paths differ only by case (FileStream.ashx vs
    # filestream.ashx) but name the same document.
    if path.lower().endswith("filestream.ashx"):
        path = path.lower()
        query = query.lower()
    return urllib.parse.urlunsplit((scheme, host, path, query, ""))


def host_of(url):
    return urllib.parse.urlsplit(url or "").netloc.lower()


def looks_like_pdf_url(url):
    p = urllib.parse.urlsplit(url or "")
    path = p.path.lower()
    if path.endswith(".pdf"):
        return True
    # Common agenda systems serve attachments without a .pdf suffix.
    if path.endswith("filestream.ashx") and "documentid=" in p.query.lower():
        return True
    if re.search(r"(^|[?&])(format|type)=pdf\b", p.query.lower()):
        return True
    return False


def guess_municipality(*texts, host=None):
    if host:
        h = host.lower().replace(".", "")
        labels = host.lower().split(".")
        for frag, name in HOST_MUNICIPALITIES:
            if frag == "tol":
                if "tol" in labels or host.startswith("tol."):
                    return name
                continue
            if frag in h:
                return name
    blob = " ".join(t for t in texts if t)
    for name in TEXT_MUNICIPALITIES:
        if re.search(r"\b" + re.escape(name) + r"\b", blob, re.I):
            return name
    return None


def guess_plan_number(*texts):
    blob = " ".join(t for t in texts if t)
    m = PLAN_NO_RE.search(blob)
    if m:
        return re.sub(r"\s+", "", m.group(1)).upper()
    m = PLAN_NO_GENERIC_RE.search(blob)
    if m:
        return re.sub(r"\s+", "", m.group(1)).upper()
    return None


def guess_date(*texts):
    blob = " ".join(t for t in texts if t)
    for i, pat in enumerate(DATE_PATTERNS):
        m = pat.search(blob)
        if not m:
            continue
        if i == 0:
            return m.group(1)
        try:
            if i == 1:
                mon, day, year = m.group(1), m.group(2), m.group(3)
            else:
                day, mon, year = m.group(1), m.group(2), m.group(3)
            mon3 = mon[:3].lower()
            names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                     "sep", "oct", "nov", "dec"]
            return f"{int(year):04d}-{names.index(mon3) + 1:02d}-{int(day):02d}"
        except (ValueError, IndexError):
            continue
    return None


def new_record(url, **kw):
    rec = {k: None for k in RECORD_FIELDS}
    rec.update({
        "url": url.strip(),
        "host": host_of(url),
        "license": "unknown",
        "redistribute": False,
        "label_status": "unlabeled",
        "aliases": [],
    })
    for k, v in kw.items():
        if k in rec and v not in (None, ""):
            rec[k] = v
    if not rec["municipality"]:
        rec["municipality"] = guess_municipality(
            rec.get("title"), rec["url"], host=rec["host"])
    return rec


# --------------------------------------------------------------------------- #
# Inputs: queries, URL lists, existing candidates
# --------------------------------------------------------------------------- #

def read_queries(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def read_url_list(path):
    """Read a .txt (one URL per line, '#' comments) or .csv URL list.

    CSV may have a header with any of: url, source_page, title, municipality,
    doc_date, plan_number. Without a header, the first column is the URL.
    Returns a list of partial records.
    """
    recs = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    if path.lower().endswith(".csv"):
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return recs
        header = [c.strip().lower() for c in rows[0]]
        if "url" in header:
            for row in rows[1:]:
                d = {header[i]: row[i].strip() for i in range(min(len(header), len(row)))}
                if d.get("url"):
                    recs.append(d)
        else:
            for row in rows:
                if row and row[0].strip().lower().startswith(("http://", "https://")):
                    recs.append({"url": row[0].strip()})
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("\t")]
            if parts[0].lower().startswith(("http://", "https://")):
                d = {"url": parts[0]}
                if len(parts) > 1 and parts[1]:
                    d["title"] = parts[1]
                if len(parts) > 2 and parts[2]:
                    d["source_page"] = parts[2]
                recs.append(d)
    return recs


def load_candidates(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return list(data.get("candidates") or [])


# --------------------------------------------------------------------------- #
# Exa (optional)
# --------------------------------------------------------------------------- #

def exa_request_body(query, num_results, include_domains=None):
    """Request shape per docs.exa.ai/reference/search (checked 2026-12-31).

    There is no file-type/PDF filter in the current API, and 'category' is
    legacy with no PDF category, so PDF intent goes in the query text and
    results are filtered afterwards by URL / content type.
    """
    body = {
        "query": query,
        "type": "auto",
        "numResults": int(num_results),
        "contents": {"highlights": True},
    }
    if include_domains:
        body["includeDomains"] = list(include_domains)
    return body


def exa_search(query, num_results, api_key, include_domains=None, timeout=60,
               opener=None):
    body = json.dumps(exa_request_body(query, num_results, include_domains)).encode()
    req = urllib.request.Request(
        EXA_SEARCH_URL, data=body, method="POST",
        headers={"x-api-key": api_key, "Content-Type": "application/json",
                 "User-Agent": USER_AGENT})
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Never echo request headers (they carry the key).
        raise RuntimeError(f"Exa search failed: HTTP {e.code}") from None


def parse_exa_response(resp, query):
    """Turn one Exa search response into (pdf_records, page_records).

    PDF results become candidates directly. Non-PDF results (agenda pages)
    are returned separately so their PDF links can be followed if asked.
    Subpage links and extras links are scanned for PDF URLs too.
    """
    pdfs, pages = [], []
    for r in (resp or {}).get("results") or []:
        url = (r.get("url") or "").strip()
        if not url:
            continue
        title = r.get("title") or ""
        snippet = " ".join(r.get("highlights") or [])
        if not snippet and r.get("text"):
            snippet = r["text"][:2000]
        published = (r.get("publishedDate") or "")[:10] or None
        common = dict(
            title=title,
            doc_date=guess_date(title, url, snippet) or published,
            plan_number=guess_plan_number(title, urllib.parse.unquote(url), snippet),
            exa_query=query,
            discovered_by="exa",
            retrieved_at=now_iso(),
        )
        if looks_like_pdf_url(url):
            pdfs.append(new_record(url, **common))
        else:
            pages.append(dict(common, url=url, snippet=snippet))
        linked = []
        for sp in r.get("subpages") or []:
            if sp.get("url"):
                linked.append(sp["url"])
        extras = r.get("extras") or {}
        linked += [u for u in extras.get("links") or [] if isinstance(u, str)]
        for lu in linked:
            lu = urllib.parse.urljoin(url, lu)
            if looks_like_pdf_url(lu) and normalize_url(lu) != normalize_url(url):
                pdfs.append(new_record(
                    lu, source_page=url, title=title, exa_query=query,
                    discovered_by="exa", retrieved_at=now_iso(),
                    doc_date=common["doc_date"],
                    plan_number=guess_plan_number(title, urllib.parse.unquote(lu))))
    return pdfs, pages


# --------------------------------------------------------------------------- #
# HTTP download + agenda-page link extraction
# --------------------------------------------------------------------------- #

class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self._href = href
                self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join(" ".join(self._text).split())))
            self._href = None


def extract_pdf_links(page_html, base_url):
    p = _LinkParser()
    try:
        p.feed(page_html)
    except Exception:  # noqa: BLE001 - malformed HTML: keep what was parsed
        pass
    out = []
    for href, text in p.links:
        full = urllib.parse.urljoin(base_url, html.unescape(href))
        if looks_like_pdf_url(full):
            out.append((full, text))
    return out


def http_get(url, max_bytes, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        ctype = (resp.headers.get("Content-Type") or "").lower()
        final = resp.geturl()
    if len(data) > max_bytes:
        raise ValueError(f"larger than {max_bytes} bytes")
    return data, ctype, final


def fetch_page_pdf_links(page, max_links=25):
    data, ctype, final = http_get(page["url"], MAX_PAGE_BYTES)
    if "pdf" in ctype or data[:5] == b"%PDF-":
        return [new_record(page["url"], **{k: page.get(k) for k in (
            "title", "doc_date", "plan_number", "exa_query", "discovered_by",
            "retrieved_at")})]
    links = extract_pdf_links(data.decode("utf-8", "replace"), final)[:max_links]
    recs = []
    for lu, text in links:
        recs.append(new_record(
            lu, source_page=page["url"], title=text or page.get("title"),
            exa_query=page.get("exa_query"),
            discovered_by=page.get("discovered_by") or "page-links",
            retrieved_at=now_iso(),
            doc_date=guess_date(text, lu) or page.get("doc_date"),
            plan_number=guess_plan_number(text, urllib.parse.unquote(lu)),
            municipality=guess_municipality(page.get("title"), host=host_of(lu)),
        ))
    return recs


def cache_name(url):
    base = os.path.basename(urllib.parse.urlsplit(url).path) or "doc"
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", urllib.parse.unquote(base))[:60]
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return hashlib.sha256(normalize_url(url).encode()).hexdigest()[:12] + "_" + base


def download_record(rec, cache_dir, timeout=90):
    """Download one candidate into cache_dir; fill sha256/bytes. Returns path or None."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, cache_name(rec["url"]))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            head = f.read(5)
        if head == b"%PDF-":
            rec["sha256"] = sha256_file(path)
            rec["bytes"] = os.path.getsize(path)
            return path
    try:
        data, ctype, _ = http_get(rec["url"], MAX_DOWNLOAD_BYTES, timeout)
    except urllib.error.HTTPError as e:
        rec["download_error"] = f"HTTP {e.code}"
        if e.code in (401, 403):
            rec["download_error"] += " (access denied or bot challenge; not bypassed)"
        return None
    except Exception as e:  # noqa: BLE001
        rec["download_error"] = f"{type(e).__name__}: {e}"[:200]
        return None
    if data[:5] != b"%PDF-":
        why = f"not a PDF (content-type {ctype or 'unknown'})"
        if re.search(r"sign\s?in|log\s?in", final, re.I):
            why = "not a PDF (redirected to a sign-in page)"
        rec["download_error"] = why
        return None
    with open(path, "wb") as f:
        f.write(data)
    rec.pop("download_error", None)
    rec["sha256"] = sha256_bytes(data)
    rec["bytes"] = len(data)
    return path


# --------------------------------------------------------------------------- #
# Triage
# --------------------------------------------------------------------------- #

def _vector_plan():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    try:
        import vector_plan  # noqa: WPS433 - optional reuse of repo detector
        return vector_plan
    except Exception:  # noqa: BLE001
        return None


def _pymupdf():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
            return pymupdf
        except ImportError:
            return None


def triage_pdf(path):
    """Cheap routing hints: page count, vector vs scanned, page-1 text."""
    out = {"pages": None, "kind": "unknown", "page1_has_text": None,
           "detector": None}
    pm = _pymupdf()
    if pm is not None:
        try:
            doc = pm.open(path)
            out["pages"] = doc.page_count
            if doc.page_count:
                page = doc[0]
                vp = _vector_plan()
                if vp is not None:
                    prof = vp.page_profile(page)
                    scanned, reason = vp.looks_scanned(prof)
                    out["kind"] = "scanned" if scanned else "vector"
                    out["scan_reason"] = reason or None
                    out["page1_profile"] = prof
                    out["detector"] = "vector_plan.looks_scanned"
                else:
                    chars = len(page.get_text().strip())
                    imgs = len(page.get_images())
                    out["kind"] = "scanned" if imgs and chars < 20 else "vector"
                    out["detector"] = "pymupdf-fallback"
                out["page1_has_text"] = bool(page.get_text().strip())
            doc.close()
            return out
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"[:200]
    if shutil.which("pdfinfo"):
        try:
            info = subprocess.run(["pdfinfo", path], capture_output=True,
                                  text=True, timeout=60).stdout
            m = re.search(r"^Pages:\s+(\d+)", info, re.M)
            if m:
                out["pages"] = int(m.group(1))
            if shutil.which("pdftotext"):
                txt = subprocess.run(["pdftotext", "-f", "1", "-l", "1", path, "-"],
                                     capture_output=True, text=True,
                                     timeout=60).stdout
                out["page1_has_text"] = bool(txt.strip())
                out["kind"] = "vector-or-ocr" if txt.strip() else "scanned-or-outlined"
            out["detector"] = "poppler"
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


# --------------------------------------------------------------------------- #
# Cheap kind guess from title / URL (triage only, never a label)
# --------------------------------------------------------------------------- #

PLAN_TITLE_RE = re.compile(
    r"subdivi[sz]i?on\s+(plan|layout|sketch)|proposed\s+subdivision|"
    r"preliminary\s+subdivision|plan\s+of\s+subdivision|subdivision\s+plan|"
    r"survey\s+plan|reference\s+plan|\bplat\b",
    re.I)
AGENDA_TITLE_RE = re.compile(
    r"agenda|minutes|staff\s+report|\breport\b|\bmemo\b|bylaw|glossary|"
    r"application\s+form|\bform\b|correspondence|proclamation|prerequisites",
    re.I)


def guess_kind(rec):
    """'plan', 'agenda_or_report' or 'unknown' from the link title and URL.

    A hint for sorting candidates before a person looks; not a label.
    """
    blob = urllib.parse.unquote((rec.get("title") or "") + " " + (rec.get("url") or ""))
    if PLAN_TITLE_RE.search(blob) and not re.search(
            r"application\s+form|staff\s+report|\breport\b", blob, re.I):
        return "plan"
    if AGENDA_TITLE_RE.search(blob):
        return "agenda_or_report"
    return "unknown"


def download_priority(rec):
    return {"plan": 0, "unknown": 1, "agenda_or_report": 2}[guess_kind(rec)]


# --------------------------------------------------------------------------- #
# Dedupe + split
# --------------------------------------------------------------------------- #

def _merge(dst, src):
    for k, v in src.items():
        if k == "aliases":
            continue
        if dst.get(k) in (None, "", []) and v not in (None, "", []):
            dst[k] = v
    if src.get("url") and normalize_url(src["url"]) != normalize_url(dst["url"]):
        if src["url"] not in dst.setdefault("aliases", []):
            dst["aliases"].append(src["url"])
    for a in src.get("aliases") or []:
        if normalize_url(a) != normalize_url(dst["url"]) and a not in dst["aliases"]:
            dst["aliases"].append(a)


def dedupe(records):
    """Dedupe by normalized URL, then by sha256 (same file at two URLs)."""
    by_url = {}
    order = []
    for r in records:
        if not r.get("url"):
            continue
        key = normalize_url(r["url"])
        if key in by_url:
            _merge(by_url[key], r)
        else:
            by_url[key] = dict(r)
            by_url[key].setdefault("aliases", [])
            order.append(key)
    by_sha = {}
    out = []
    for key in order:
        r = by_url[key]
        sha = r.get("sha256")
        if sha and sha in by_sha:
            _merge(by_sha[sha], r)
            continue
        if sha:
            by_sha[sha] = r
        out.append(r)
    return out


def assign_split(rec, heldout_frac=0.30, salt="plat2json-corpus-v1"):
    """Deterministic dev/heldout from sha256(salt + content sha256 or URL)."""
    if rec.get("sha256"):
        basis, val = "sha256", rec["sha256"]
    else:
        basis, val = "url", normalize_url(rec["url"])
    h = hashlib.sha256(f"{salt}:{val}".encode()).hexdigest()
    bucket = int(h[:8], 16) / 0x100000000
    rec["split"] = "heldout" if bucket < heldout_frac else "dev"
    rec["split_basis"] = basis
    return rec["split"]


def finalize(records, heldout_frac=0.30):
    recs = dedupe(records)
    for r in recs:
        for k in RECORD_FIELDS:
            r.setdefault(k, [] if k == "aliases" else None)
        r["license"] = r.get("license") or "unknown"
        r["redistribute"] = False
        r["label_status"] = r.get("label_status") or "unlabeled"
        r["kind_guess"] = guess_kind(r)
        if not r.get("municipality"):
            r["municipality"] = guess_municipality(
                r.get("title"), urllib.parse.unquote(r["url"]), host=r.get("host"))
        assign_split(r, heldout_frac)
    recs.sort(key=lambda r: normalize_url(r["url"]))
    return recs


def write_candidates(path, recs, meta=None):
    doc = {
        "schema_version": SCHEMA_VERSION,
        "_doc": ("Unlabeled eval CANDIDATES found by eval/corpus/find_plans.py. "
                 "URL + sha256 only; PDFs are not committed (license unknown, "
                 "redistribute false). Held-out records are never used for "
                 "prompts, few-shot examples or tuning."),
        "generated_at": now_iso(),
        "counts": {
            "total": len(recs),
            "dev": sum(1 for r in recs if r.get("split") == "dev"),
            "heldout": sum(1 for r in recs if r.get("split") == "heldout"),
            "downloaded": sum(1 for r in recs if r.get("sha256")),
        },
    }
    if meta:
        doc["run"] = meta
    doc["candidates"] = recs
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", default=DEFAULT_QUERIES,
                    help="queries file for Exa mode (default: eval/corpus/queries_bc.txt)")
    ap.add_argument("--urls", action="append", default=[],
                    help="hand-supplied URL list (.txt or .csv); repeatable")
    ap.add_argument("--candidates", action="append", default=[],
                    help="existing candidates JSON to re-verify/merge; repeatable")
    ap.add_argument("--out", required=True, help="candidates JSON to write")
    ap.add_argument("--download", metavar="DIR",
                    help="download PDFs into DIR (outside git) and fill sha256/bytes/triage")
    ap.add_argument("--max-results", type=int, default=10,
                    help="Exa numResults per query, 1..100 (default 10)")
    ap.add_argument("--max-queries", type=int, default=3,
                    help="cap on Exa requests per run (default 3)")
    ap.add_argument("--include-domain", action="append", default=[],
                    help="Exa includeDomains entry; repeatable")
    ap.add_argument("--max-downloads", type=int, default=None,
                    help="cap on download attempts; plan-titled candidates go first")
    ap.add_argument("--follow-pages", action="store_true",
                    help="fetch non-PDF Exa results (agenda pages) and collect their PDF links")
    ap.add_argument("--offline", action="store_true",
                    help="never call Exa, even if EXA_API_KEY is set")
    ap.add_argument("--heldout-frac", type=float, default=0.30,
                    help="fraction assigned to heldout (default 0.30)")
    return ap


def main(argv=None, env=None):
    args = build_parser().parse_args(argv)
    env = os.environ if env is None else env
    api_key = (env.get("EXA_API_KEY") or "").strip()
    use_exa = bool(api_key) and not args.offline
    max_results = max(1, min(100, args.max_results))

    records = []
    meta = {"mode": "exa" if use_exa else "offline", "exa_requests": 0,
            "queries": [], "pages_followed": 0}

    for path in args.candidates:
        records += load_candidates(path)
    for path in args.urls:
        for d in read_url_list(path):
            records.append(new_record(
                d["url"], source_page=d.get("source_page"), title=d.get("title"),
                municipality=d.get("municipality"), doc_date=d.get("doc_date"),
                plan_number=d.get("plan_number"), discovered_by="url-list",
                retrieved_at=now_iso()))

    if use_exa:
        queries = read_queries(args.queries)[: max(0, args.max_queries)]
        for q in queries:
            try:
                resp = exa_search(q, max_results, api_key, args.include_domain)
            except Exception as e:  # noqa: BLE001
                print(f"[exa] query failed: {e}", file=sys.stderr)
                meta["exa_requests"] += 1
                continue
            meta["exa_requests"] += 1
            meta["queries"].append(q)
            pdfs, pages = parse_exa_response(resp, q)
            records += pdfs
            if args.follow_pages:
                for pg in pages:
                    try:
                        records += fetch_page_pdf_links(pg)
                        meta["pages_followed"] += 1
                    except Exception as e:  # noqa: BLE001
                        print(f"[page] {pg['url']}: {type(e).__name__}", file=sys.stderr)
            meta.setdefault("non_pdf_results", 0)
            meta["non_pdf_results"] += len(pages)
            cost = (resp.get("costDollars") or {}).get("total")
            if cost is not None:
                meta["exa_cost_dollars"] = round(meta.get("exa_cost_dollars", 0) + float(cost), 6)
    else:
        why = "--offline" if args.offline else "EXA_API_KEY not set"
        print(f"[offline] Exa skipped ({why}); using URL lists / candidates only.")

    records = finalize(records, args.heldout_frac)

    if args.download:
        order = sorted(records, key=download_priority)
        if args.max_downloads is not None:
            order = order[: max(0, args.max_downloads)]
        meta["download_attempts"] = len(order)
        for r in order:
            path = download_record(r, args.download)
            if path:
                r["triage"] = triage_pdf(path)
        records = finalize(records, args.heldout_frac)

    write_candidates(args.out, records, meta)
    c = {"dev": 0, "heldout": 0}
    for r in records:
        c[r["split"]] = c.get(r["split"], 0) + 1
    print(f"[{meta['mode']}] {len(records)} candidates "
          f"(dev {c['dev']}, heldout {c['heldout']}; "
          f"Exa requests {meta['exa_requests']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
